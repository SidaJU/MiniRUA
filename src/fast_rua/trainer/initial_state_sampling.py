"""Skip previously all-success initial states while retaining occasional recovery probes."""

import copy
import json
import math
import logging
import random
from dataclasses import asdict, dataclass


def initial_state_key(extra_info: dict) -> str:
    """Identify the environment and its complete constructor arguments, not just a task or row index."""
    env = extra_info.get("env")
    if isinstance(env, str):
        env = json.loads(env)
    tools = extra_info.get("tool_selection")
    if not isinstance(env, dict) or not tools:
        raise ValueError("Initial-state sampling requires EpisodeDataset extra_info.env and tool_selection")
    return json.dumps({"tools": sorted(tools), "env": env}, sort_keys=True, separators=(",", ":"))


@dataclass
class InitialStateStats:
    judged_groups: int = 0
    all_one_groups: int = 0
    downweighted: bool = False
    non_all_one_streak: int = 0
    skip_probability: float = 0.0


class InitialStateSampling:
    """A marked candidate is skipped using its own probability, increased on repeated all-one feedback.

    Feedback is one complete group of binary rewards. A single all-one group puts its initial state on the list;
    Recovery requires consecutive groups with at least recovery_min_failures non-successes each. All-zero groups
    count toward recovery but are not downweighted.
    Observed UIDs prevent replaying feedback after checkpoint resume; retain only those still in TransferQueue.
    """

    STATE_KEY = "fast_rua_initial_state_sampling"

    def __init__(
        self, *, skip_probability: float = 0.8, recovery_groups: int = 2,
        recovery_min_failures: int = 1, seed: int = 42,
        skip_probability_increment: float = 0.0, max_skip_probability: float | None = None,
    ):
        if not 0 <= skip_probability < 1:
            raise ValueError("initial_state_sampling.skip_probability must be in [0, 1), so recovery probes remain possible")
        if type(recovery_groups) is not int or recovery_groups < 1:
            raise ValueError("initial_state_sampling.recovery_groups must be a positive integer")
        if type(recovery_min_failures) is not int or recovery_min_failures < 1:
            raise ValueError("initial_state_sampling.recovery_min_failures must be a positive integer")
        if not math.isfinite(skip_probability_increment) or skip_probability_increment < 0:
            raise ValueError("initial_state_sampling.skip_probability_increment must be finite and nonnegative")
        if max_skip_probability is None:
            max_skip_probability = skip_probability
        if not skip_probability <= max_skip_probability < 1:
            raise ValueError("initial_state_sampling.max_skip_probability must be >= skip_probability and < 1")
        self.skip_probability = skip_probability
        self.skip_probability_increment = skip_probability_increment
        self.max_skip_probability = max_skip_probability
        self.recovery_groups = recovery_groups
        self.recovery_min_failures = recovery_min_failures
        self.rng = random.Random(seed)
        self.states: dict[str, InitialStateStats] = {}
        self.observed_uids: set[str] = set()
        self.candidates = 0
        self.skipped = 0
        self.recoveries = 0
        self.reported_skipped = 0
        self.legacy_candidates = 0
        self.legacy_skipped = 0

    def accept(self, key: str) -> bool:
        """Decide only after checking room for this candidate's entire rollout group."""
        self.candidates += 1
        stats = self.states.get(key)
        skip = stats is not None and stats.downweighted and self.rng.random() < stats.skip_probability
        self.skipped += int(skip)
        return not skip

    def observe(self, uid: str, key: str, values: list[float], *, rollout_n: int) -> None:
        if uid in self.observed_uids:
            return
        if len(values) != rollout_n or rollout_n < 2 or any(value not in (0.0, 1.0) for value in values):
            raise ValueError("Initial-state sampling requires one binary reward per rollout in a complete group (n >= 2)")
        if self.recovery_min_failures > rollout_n:
            raise ValueError("initial_state_sampling.recovery_min_failures cannot exceed rollout.n")
        self.observed_uids.add(uid)
        stats = self.states.setdefault(key, InitialStateStats())
        stats.judged_groups += 1
        if all(value == 1.0 for value in values):
            stats.all_one_groups += 1
            stats.skip_probability = (
                min(self.max_skip_probability, stats.skip_probability + self.skip_probability_increment)
                if stats.downweighted else self.skip_probability
            )
            stats.downweighted = True
            stats.non_all_one_streak = 0
        elif stats.downweighted:
            if sum(value != 1.0 for value in values) < self.recovery_min_failures:
                stats.non_all_one_streak = 0
                return
            stats.non_all_one_streak += 1
            if stats.non_all_one_streak >= self.recovery_groups:
                stats.downweighted = False
                stats.skip_probability = 0.0
                stats.non_all_one_streak = 0
                self.recoveries += 1

    def metrics(self) -> dict:
        return {
            "counting_version": 2,
            "tracked_states": len(self.states),
            "downweighted_states": sum(state.downweighted for state in self.states.values()),
            "candidates_total": self.candidates,
            "skipped_total": self.skipped,
            "recoveries_total": self.recoveries,
            "legacy_candidates_total": self.legacy_candidates,
            "legacy_skipped_total": self.legacy_skipped,
        }

    def pass_rate_metrics(self, group_rates: list[float], *, rollout_n: int) -> dict:
        """Report the interval since the last training batch, with skipped groups imputed as all-success.

        This is a historical-success estimate, not an unbiased evaluation of the current policy. Completed groups
        and skipped candidates can straddle sampling boundaries; pending/failed groups are not imputed as successes.
        """
        skipped_groups = self.skipped - self.reported_skipped
        self.reported_skipped = self.skipped
        judged_groups = len(group_rates)
        success_group_sum = sum(group_rates)
        metrics = {
            "skipped_groups": skipped_groups,
            "skipped_trajectories": skipped_groups * rollout_n,
            "judged_groups": judged_groups,
            "judged_trajectories": judged_groups * rollout_n,
            "observed_successes": success_group_sum * rollout_n,
        }
        if judged_groups:
            metrics["success_rate_observed"] = success_group_sum / judged_groups
        if judged_groups + skipped_groups:
            metrics["success_rate_skip_imputed"] = (success_group_sum + skipped_groups) / (
                judged_groups + skipped_groups
            )
        return metrics

    def report(self) -> dict:
        return {
            "version": 3,
            "skip_probability": self.skip_probability,
            "skip_probability_increment": self.skip_probability_increment,
            "max_skip_probability": self.max_skip_probability,
            "recovery_groups": self.recovery_groups,
            "recovery_min_failures": self.recovery_min_failures,
            **self.metrics(),
            "states": {key: asdict(value) for key, value in sorted(self.states.items())},
        }

    def state_dict(self) -> dict:
        return {
            **self.report(),
            "rng_state": self.rng.getstate(),
            "observed_uids": sorted(self.observed_uids),
            "reported_skipped_total": self.reported_skipped,
        }

    def load_state_dict(self, state: dict) -> None:
        if state["version"] not in (1, 2, 3):
            raise ValueError("Unsupported initial-state sampling checkpoint version")
        if (state["skip_probability"], state["recovery_groups"]) != (self.skip_probability, self.recovery_groups):
            raise ValueError("Keep initial-state skip_probability and recovery_groups unchanged when resuming")
        if state.get("recovery_min_failures", 1) != self.recovery_min_failures:
            raise ValueError("Keep initial-state recovery_min_failures unchanged when resuming")
        if (
            state.get("skip_probability_increment", 0.0) != self.skip_probability_increment
            or state.get("max_skip_probability", state["skip_probability"]) != self.max_skip_probability
        ):
            raise ValueError("Keep initial-state skip_probability_increment and max_skip_probability unchanged when resuming")
        restored_states = {}
        for key, value in state["states"].items():
            value = dict(value)
            # Version 1/2 checkpoints used one fixed probability for all marked layouts.
            value.setdefault("skip_probability", self.skip_probability if value["downweighted"] else 0.0)
            probability = value["skip_probability"]
            if value["downweighted"] and not self.skip_probability <= probability <= self.max_skip_probability:
                raise ValueError("Invalid per-layout skip_probability in checkpoint")
            restored_states[key] = InitialStateStats(**value)
        self.states = restored_states
        self.observed_uids = set(state["observed_uids"])
        self.rng.setstate(state["rng_state"])
        self.candidates = state["candidates_total"]
        self.skipped = state["skipped_total"]
        self.recoveries = state["recoveries_total"]
        # Older checkpoints had cumulative skips only: do not count that whole history in the next interval.
        self.reported_skipped = state.get("reported_skipped_total", self.skipped)
        self.legacy_candidates = state.get("legacy_candidates_total", 0)
        self.legacy_skipped = state.get("legacy_skipped_total", 0)
        if state["version"] == 1:
            # Version 1 counted decisions even when simulators were full. Keep those totals for audit only;
            # flags, recovery streaks, deduplication and RNG above remain valid and are preserved.
            self.legacy_candidates += self.candidates
            self.legacy_skipped += self.skipped
            self.candidates = self.skipped = self.reported_skipped = 0


class InitialStateDataLoader:
    """Keep adaptive feedback/RNG in the same data.pt snapshot as the dataloader cursor.

    The wrapper also accepts old checkpoints, or strips adaptive state when resuming with the feature disabled.
    Feedback is restored immediately, before replay-buffer polling or the first dataloader iteration.
    """

    DATASET_SIZE_KEY = "fast_rua_dataset_size"

    def __init__(self, dataloader, sampling: InitialStateSampling | None, *, resume_source_dataset_size: int | None = None):
        self.dataloader = dataloader
        self.sampling = sampling
        self.resume_source_dataset_size = resume_source_dataset_size

    def __getattr__(self, name):
        return getattr(self.dataloader, name)

    def __iter__(self):
        return iter(self.dataloader)

    def __len__(self):
        return len(self.dataloader)

    def state_dict(self) -> dict:
        state = dict(self.dataloader.state_dict())
        state[self.DATASET_SIZE_KEY] = len(self.dataloader.dataset)
        if self.sampling is not None:
            state[InitialStateSampling.STATE_KEY] = self.sampling.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        state = copy.copy(state)
        source_size = state.pop(self.DATASET_SIZE_KEY, self.resume_source_dataset_size)
        target_size = len(self.dataloader.dataset)
        sampling_state = state.pop(InitialStateSampling.STATE_KEY, None)
        if source_size is not None and source_size != target_size:
            if self.resume_source_dataset_size is None:
                raise ValueError("Dataset size changed; set resume_source_dataset_size explicitly to reset the cursor")
            if source_size != self.resume_source_dataset_size:
                raise ValueError("Checkpoint dataset size differs from the explicitly configured source size")
            if self.sampling is None or sampling_state is None:
                raise ValueError("Dataset expansion resume requires saved initial-state sampling state")
            self.sampling.load_state_dict(sampling_state)
            logging.getLogger(__name__).warning(
                "Dataset size changed %s -> %s: restored %s layout states; starting a fresh dataloader cursor",
                source_size, target_size, len(self.sampling.states),
            )
            return
        if self.sampling is not None and sampling_state is not None:
            self.sampling.load_state_dict(sampling_state)
        self.dataloader.load_state_dict(state)
