import json
import pkgutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import transfer_queue as tq
from omegaconf import DictConfig
from tensordict import TensorDict

from fast_rua.envs.tool import EnvironmentTool
from fast_rua.trainer.initial_state_sampling import InitialStateDataLoader, InitialStateSampling, initial_state_key
from fast_rua.trainer.replay_buffer import PearReplayBuffer
from fast_rua.utils.logging_utils import get_logger
from verl.trainer.ppo.v1 import get_trainer_cls
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.workers.rollout.llm_server import LLMServerManager

logger = get_logger(__name__, default_level="INFO")  # what a resume restored belongs to a run's log


@dataclass
class RestoredGroup:
    """A prompt group in flight at the checkpoint: its uid, its dispatch step and the sessions it had not finished."""

    uid: str
    dispatch_step: int
    unfinished_session_ids: list[int]
    tool_selection: list[str] | None  # the tools its row selects, under whose session caps it runs


class SessionCapMixin:
    """What a verl trainer does differently under Fast-RUA's replay buffer: it builds the buffer and tags each prompt with
    the tools its row selects."""

    def _replay_buffer_class(self, sampler_cls: type) -> type[PearReplayBuffer]:
        # a class PearReplayBuffer does not extend is a custom sampler, which verl's trainer would build instead of
        # its own replay buffer and this one would silently ignore
        if not issubclass(PearReplayBuffer, sampler_cls):
            raise ValueError(
                "trainer.v1.sampler.custom_sampler is not supported: Fast-RUA's trainers build PearReplayBuffer"
            )

        return PearReplayBuffer

    def _replay_buffer_kwargs(self, replay_buffer_kwargs: dict[str, Any]) -> dict[str, Any]:
        max_inflight_sessions = self.config.trainer.v1.sampler.max_inflight_sessions

        return dict(
            replay_buffer_kwargs,
            initial_state_sampling=getattr(self, "_initial_state_sampling", None),
            rollout_n=self.config.actor_rollout_ref.rollout.n,
            max_inflight_sessions=max_inflight_sessions,
            # within the run's cap, what each family's servers take at once
            max_inflight_sessions_by_tool=None if max_inflight_sessions is None else self._session_caps_by_tool(),
        )

    def _session_caps_by_tool(self) -> dict[str, int]:
        """The session cap of every tool of the run whose family sets one (BaseEnv.session_cap), by the tool's name:
        its env class."""
        tool_configs = EnvironmentTool.load_configs(self.config.actor_rollout_ref.rollout.multi_turn.tool_config_path)
        session_caps = {
            config["env_class"]: pkgutil.resolve_name(config["env_class"]).session_cap(config)
            for config in tool_configs
        }
        session_caps = {tool: session_cap for tool, session_cap in session_caps.items() if session_cap is not None}
        logger.info("Session caps by tool: %s", session_caps)

        return session_caps

    def _submit_batch_to_rollout(self, batch: TensorDict) -> int:
        if self.replay_buffer.max_inflight_sessions is not None and "__rollout_n__" in batch:
            raise ValueError(
                "max_inflight_sessions counts every group as rollout.n sessions: no per-prompt __rollout_n__"
            )

        return super()._submit_batch_to_rollout(batch)

    def _prompt_tags(self, batch: TensorDict) -> list[dict]:
        tags = super()._prompt_tags(batch)
        # a session cap per tool counts the group under the tools its row selects
        for tag, tool_selection in zip(tags, self._tool_selections(batch), strict=True):
            tag["tool_selection"] = tool_selection

        if getattr(self, "_initial_state_sampling", None) is not None:
            for tag, extra_info in zip(tags, tu.get(batch, "extra_info"), strict=True):
                tag["initial_state_key"] = initial_state_key(extra_info)

        return tags

    def _stamped_batch(self, rows: list[TensorDict]) -> TensorDict:
        """The rows as one batch that carries the trainer's step."""
        batch = rows[0] if len(rows) == 1 else tu.concat_tensordict(rows)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)

        return batch

    @staticmethod
    def _tool_selections(batch: TensorDict) -> list[list[str] | None]:
        """Each row's ``extra_info.tool_selection`` as a list (None without one): the tools whose session caps count
        its group."""
        extra_infos = tu.get(batch, "extra_info", default=[None] * len(batch))
        if not isinstance(extra_infos, list):  # one value stored for every row of the batch
            extra_infos = [extra_infos] * len(batch)
        tool_selections = [(extra_info or {}).get("tool_selection") for extra_info in extra_infos]

        return [None if tool_selection is None else list(tool_selection) for tool_selection in tool_selections]

    @staticmethod
    def _take_tool_room(
        free_sessions_by_tool: dict[str, int], tool_selection: list[str] | None, session_n: int
    ) -> bool:
        """Whether session_n sessions of a group whose row selects tool_selection fit the room left of every capped
        tool it selects, which they then take."""
        capped_tools = [tool for tool in tool_selection or () if tool in free_sessions_by_tool]
        if any(free_sessions_by_tool[tool] < session_n for tool in capped_tools):
            return False

        for tool in capped_tools:
            free_sessions_by_tool[tool] -= session_n

        return True


class SessionTrainerMixin(SessionCapMixin):
    """Session-limited sampling and checkpoint recovery shared by both Fast-RUA training modes."""

    # verl's in-flight statuses and the one of a restored group still waiting for room under the session cap
    INFLIGHT_PROMPT_STATUSES = (*PPOTrainer.INFLIGHT_PROMPT_STATUSES, PearReplayBuffer.QUEUED_STATUS)

    def __init__(self, config: DictConfig) -> None:
        # trainer.v1.trainer_mode names the verl trainer whose config a run reads: the one this trainer extends
        mode_trainer = get_trainer_cls(config.trainer.v1.trainer_mode)
        if not isinstance(self, mode_trainer):
            raise ValueError(
                f"trainer.v1.trainer_mode={config.trainer.v1.trainer_mode} selects {mode_trainer.__name__}, "
                f"which {type(self).__name__} does not extend"
            )

        settings = config.trainer.v1.sampler.get("initial_state_sampling", {})
        self._initial_state_sampling = None
        if settings.get("enable", False):
            filtering = config.algorithm.get("filter_groups", {})
            if not filtering.get("enable", False) or filtering.get("metric") not in ("reward", "success"):
                raise ValueError(
                    "Initial-state sampling requires algorithm.filter_groups.enable=true and "
                    "a binary metric (reward or success)"
                )
            if config.actor_rollout_ref.rollout.n < 2:
                raise ValueError("Initial-state sampling requires rollout.n >= 2")
            if settings.get("recovery_min_failures", 1) > config.actor_rollout_ref.rollout.n:
                raise ValueError("initial_state_sampling.recovery_min_failures cannot exceed rollout.n")
            self._initial_state_sampling = InitialStateSampling(
                skip_probability=settings.get("skip_probability", 0.8),
                skip_probability_increment=settings.get("skip_probability_increment", 0.0),
                max_skip_probability=settings.get("max_skip_probability"),
                recovery_groups=settings.get("recovery_groups", 2),
                recovery_min_failures=settings.get("recovery_min_failures", 1),
                seed=settings.get("seed", 42),
            )

        super().__init__(config)
        # restored in-flight prompt groups the refill sends first, under the session cap
        self._reissue_queue: list[RestoredGroup] = []

    def _init_dataloader(self) -> None:
        super()._init_dataloader()
        self.train_dataloader = InitialStateDataLoader(
            self.train_dataloader, self._initial_state_sampling,
            resume_source_dataset_size=self.config.trainer.v1.sampler.get("resume_source_dataset_size"),
        )
        # Read metadata without advancing the shuffled loader or tokenizing prompts. An empty selection also
        # matters: uncapped rows must still run when every capped environment is full.
        dataframe = getattr(self.train_dataset, "dataframe", None)
        self._dataset_tool_selections = None
        if dataframe is not None and "extra_info" in dataframe.column_names:
            self._dataset_tool_selections = {
                tuple(sorted((info or {}).get("tool_selection") or ())) for info in dataframe["extra_info"]
            }

    def _accept_initial_state(self, batch: TensorDict) -> bool:
        sampling = getattr(self, "_initial_state_sampling", None)
        if sampling is None:
            return True
        extra_infos = tu.get(batch, "extra_info")
        if len(extra_infos) != 1:
            raise ValueError("Initial-state sampling requires data.gen_batch_size=1")
        return sampling.accept(initial_state_key(extra_infos[0]))

    def _fetch_one_gen_batch(self, *, apply_initial_state_sampling: bool = True) -> TensorDict:
        # Capped refill defers this decision until the candidate's environment has room.
        while True:
            batch = super()._fetch_one_gen_batch()
            if not apply_initial_state_sampling or self._accept_initial_state(batch):
                return batch

    def _has_any_tool_room(self, free_sessions_by_tool: dict[str, int], session_n: int) -> bool:
        selections = getattr(self, "_dataset_tool_selections", None)
        # Custom datasets without a metadata catalog retain bounded scanning of their rows.
        return selections is None or any(
            self._take_tool_room(dict(free_sessions_by_tool), selection, session_n) for selection in selections
        )

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        best = self.config.trainer.get("best_checkpoint", {})
        if best.get("enable", False):
            if self.config.actor_rollout_ref.actor.get("checkpoint", {}).get("async_save", False):
                raise ValueError("best_checkpoint requires synchronous checkpoint saving")
            from fast_rua.trainer.best_checkpoint import METRIC, preserve_best

            metric = best.get("metric", METRIC)
            if metric in metrics:
                preserve_best(
                    self.config.run_dir, self.config.trainer.default_local_dir,
                    global_steps, float(metrics[metric]), metric,
                )

    def _save_checkpoint(self) -> None:
        if self._initial_state_sampling is not None:
            # Human-readable table; data.pt below contains the same feedback plus RNG/deduplication state.
            # Write before the parent's latest-checkpoint tracker can advertise this step as resumable.
            folder = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "initial_state_sampling.json"
            temp = path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(self._initial_state_sampling.report(), indent=2) + "\n")
            temp.replace(path)
        super()._save_checkpoint()

    def _reissue_prompt_groups(self, inflight_uids: list[str], items: dict[str, dict], partition_id: str) -> int:
        """Run the sessions that checkpointed in-flight prompt groups had not stored, under the session cap when one is
        set."""
        # a group keeps the sessions it stored and its dispatch step, so the staleness of the sessions still to run is
        # counted from the policy that generated the stored ones; a group already too stale to be trained starts over
        inflight_uid_set = set(inflight_uids)
        stored_keys_by_uid, unwritten_keys = defaultdict(list), []

        for key, tag in items.items():
            uid = key.split("_", 1)[0]
            if not tag.get("is_prompt", False) and uid in inflight_uid_set:
                # a put registers its keys, writes their fields, then sets their tags: a key without its tag was being
                # written when the checkpoint was taken and holds no data, so its session runs again
                if "status" in tag:
                    stored_keys_by_uid[uid].append(key)
                else:
                    unwritten_keys.append(key)
        if unwritten_keys:
            tq.kv_clear(keys=unwritten_keys, partition_id=partition_id)
            logger.info("Dropped %d trajectories the checkpoint caught before their data landed", len(unwritten_keys))

        stale_uids = {
            uid
            for uid in stored_keys_by_uid
            if self.replay_buffer.is_stale(self.global_steps, items[uid]["global_steps"])
        }
        stale_keys = [key for uid in stale_uids for key in stored_keys_by_uid[uid]]
        if stale_keys:
            tq.kv_clear(keys=stale_keys, partition_id=partition_id)

        rollout_n = self.config.actor_rollout_ref.rollout.n
        restored_groups, complete_uids = [], []
        for uid in inflight_uids:
            stored_session_ids = (
                set() if uid in stale_uids else {int(key.split("_")[1]) for key in stored_keys_by_uid[uid]}
            )
            unfinished_session_ids = [
                session_id for session_id in range(rollout_n) if session_id not in stored_session_ids
            ]
            if not unfinished_session_ids:
                complete_uids.append(uid)
            else:
                dispatch_step = items[uid]["global_steps"] if stored_session_ids else self.global_steps
                restored_groups.append(
                    RestoredGroup(
                        uid=uid,
                        dispatch_step=dispatch_step,
                        unfinished_session_ids=unfinished_session_ids,
                        tool_selection=items[uid].get("tool_selection"),
                    )
                )

        # every session was stored before the group's terminal status was written
        if complete_uids:
            tags = [
                {"is_prompt": True, "status": "finished", "global_steps": items[uid]["global_steps"]}
                for uid in complete_uids
            ]
            tq.kv_batch_put(keys=complete_uids, partition_id=partition_id, tags=tags)

        if self.replay_buffer.max_inflight_sessions is None:
            self._reissue_groups(restored_groups, partition_id)
        elif restored_groups:
            # sent at once, the restored groups' sessions would exceed the cap: the refill sends them first, as room
            # frees up
            tags = [
                {"is_prompt": True, "status": PearReplayBuffer.QUEUED_STATUS, "global_steps": group.dispatch_step}
                for group in restored_groups
            ]
            tq.kv_batch_put(keys=[group.uid for group in restored_groups], partition_id=partition_id, tags=tags)
            self._reissue_queue = restored_groups

        unfinished_session_n = sum(len(group.unfinished_session_ids) for group in restored_groups)
        kept_session_n = len(inflight_uids) * rollout_n - unfinished_session_n
        logger.info(
            "%s %d in-flight prompts with %d sessions to run; kept %d stored sessions, %d groups complete, "
            "%d stale groups restarted",
            "Re-issued" if self.replay_buffer.max_inflight_sessions is None else "Queued",
            len(restored_groups),
            unfinished_session_n,
            kept_session_n,
            len(complete_uids),
            len(stale_uids),
        )

        return len(restored_groups)

    def _add_batch_to_generate(self) -> None:
        # with a session cap the replay buffer keeps the rollout fed while it samples
        if self.replay_buffer.max_inflight_sessions is None:
            super()._add_batch_to_generate()

    def _add_prompts_to_generate(self, num_prompts: int, free_sessions_by_tool: dict[str, int] | None = None) -> int:
        """Fill the room of num_prompts groups' sessions, the queued restored groups' sessions before fresh prompts; a
        group whose row selects a tool without room for its sessions (free_sessions_by_tool, by tool) stays out."""
        rollout_n = self.config.actor_rollout_ref.rollout.n
        free_session_n = num_prompts * rollout_n
        free_sessions_by_tool = dict(free_sessions_by_tool or {})  # what is left of each capped tool's room

        # the restored groups in their order, up to the first that does not fit the room; one whose tool has no room for
        # it keeps its place in the queue
        reissue_groups, queued_groups = [], []
        for index, group in enumerate(self._reissue_queue):
            session_n = len(group.unfinished_session_ids)
            if session_n > free_session_n:
                queued_groups += self._reissue_queue[index:]
                break
            if self._take_tool_room(free_sessions_by_tool, group.tool_selection, session_n):
                reissue_groups.append(group)
                free_session_n -= session_n
            else:
                queued_groups.append(group)

        self._reissue_queue = queued_groups
        if reissue_groups:
            self._reissue_groups(reissue_groups)
        if free_session_n < rollout_n:
            return len(reissue_groups)

        if not free_sessions_by_tool:
            batch = self._next_train_batch(free_session_n // rollout_n)
            return len(reissue_groups) + self._submit_batch_to_rollout(batch)

        # fresh prompts one at a time (an async dataloader fetches single prompts): one whose tool has no room is
        # skipped, to come again in a later pass of the dataloader; at most num_prompts are skipped, the next refill
        # goes on
        rows, skipped_n = [], 0
        while free_session_n >= rollout_n and skipped_n < num_prompts:
            if not self._has_any_tool_room(free_sessions_by_tool, rollout_n):
                break
            row = self._fetch_one_gen_batch(apply_initial_state_sampling=False)
            selection = self._tool_selections(row)[0]
            if not self._take_tool_room(dict(free_sessions_by_tool), selection, rollout_n):
                skipped_n += 1
                continue
            if not self._accept_initial_state(row):
                continue
            self._take_tool_room(free_sessions_by_tool, selection, rollout_n)
            rows.append(row)
            free_session_n -= rollout_n

        if not rows:
            return len(reissue_groups)

        return len(reissue_groups) + self._submit_batch_to_rollout(self._stamped_batch(rows))

    def _reissue_groups(self, restored_groups: list[RestoredGroup], partition_id: str = "train") -> None:
        """Dispatch the sessions restored prompt groups have yet to run, one batch per dispatch step."""
        for dispatch_step in sorted({group.dispatch_step for group in restored_groups}):
            step_groups = [group for group in restored_groups if group.dispatch_step == dispatch_step]
            uids = [group.uid for group in step_groups]
            batch = tq.kv_batch_get(keys=uids, partition_id=partition_id)
            # the batch's step tags the trajectories it produces: the new sessions join the stored ones under it
            tu.assign_non_tensor_data(batch, "global_steps", dispatch_step)
            tu.assign_non_tensor_stack(
                batch, "__unfinished_session_ids__", [group.unfinished_session_ids for group in step_groups]
            )

            tags = [{"is_prompt": True, "status": "pending", "global_steps": dispatch_step} for _ in uids]
            tq.kv_batch_put(keys=uids, partition_id=partition_id, tags=tags)
            self.agent_loop_manager.generate_sequences(batch)


class PearTrainer(SessionTrainerMixin, PPOTrainerSeparateAsync):
    """Independent trainer and rollout pools, with standalone replicas initialized in parallel."""

    def _setup(self) -> None:
        # next to hybrid replicas the standalone ranks follow theirs, which the training worker group sets
        if self._enable_hybrid_replicas:
            super()._setup()
            return

        # without them the standalone servers start while the training engines initialize (on nodes of another role)
        with ThreadPoolExecutor(max_workers=1) as executor:
            self._standalone_server_manager_future = executor.submit(
                LLMServerManager.create, config=self._standalone_config(), start_rank=0
            )
            super()._setup()

    def _create_standalone_server_manager(self) -> LLMServerManager:
        if self._enable_hybrid_replicas:
            return super()._create_standalone_server_manager()

        return self._standalone_server_manager_future.result()


class PearSerialTrainer(SessionTrainerMixin, PPOTrainerColocateAsync):
    """All GPUs alternate between generation and training; unfinished episodes resume after weight sync.

    The upstream name is colocate_async because episode requests are asynchronous. GPU phases are serial:
    on_sample_end closes generation and sleeps every replica before the actor runs; on_step_end installs
    committed weights before reopening generation. Environment CPU calls already issued may finish meanwhile.
    """

    def __init__(self, config: DictConfig) -> None:
        rollout = config.actor_rollout_ref.rollout
        if not config.actor_rollout_ref.hybrid_engine or not rollout.enable_sleep_mode or not rollout.free_cache_engine:
            raise ValueError("Serial training requires hybrid_engine, rollout.enable_sleep_mode and free_cache_engine")
        if rollout.get("custom", {}).get("lmcache", {}).get("enable", False):
            raise ValueError("Serial training uses sleep mode; disable the LMCache CUDA IPC sidecar")
        if rollout.nnodes != 0:
            raise ValueError("Serial training reuses the trainer pool; rollout.nnodes must be 0")
        actor = config.actor_rollout_ref.actor
        world_size = config.trainer.nnodes * config.trainer.n_gpus_per_node
        sp = actor.fsdp_config.ulysses_sequence_parallel_size
        if world_size % sp or (actor.ppo_mini_batch_size * rollout.n) % (world_size // sp):
            raise ValueError("Serial training requires a mini-batch divisible by the data-parallel size")
        # Run the same rollout validation as init_model before allocating GPU workers.
        omega_conf_to_dataclass(rollout)
        super().__init__(config)

    def on_sample_begin(self):
        logger.info("SERIAL_PHASE sample step=%s: all nodes generating", self.global_steps)
        super().on_sample_begin()

    def on_sample_end(self):
        logger.info("SERIAL_PHASE pause step=%s: abort generation and release inference memory", self.global_steps)
        with marked_timer("pause_rollout", self.timing_raw, color="cyan"):
            super().on_sample_end()
        logger.info("SERIAL_PHASE update step=%s: all nodes available for training", self.global_steps)

    def on_step_end(self):
        logger.info("SERIAL_PHASE sync step=%s: install weights before resuming generation", self.global_steps)
        super().on_step_end()
        logger.info("SERIAL_PHASE ready step=%s: generation resumed", self.global_steps)
