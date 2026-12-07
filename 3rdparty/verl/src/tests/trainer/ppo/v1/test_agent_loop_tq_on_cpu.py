# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio

import torch

from verl.trainer.ppo.v1.agent_loop_tq import _settle_session_tasks


def test_settle_session_tasks_waits_for_siblings_after_failure():
    async def run():
        settled = asyncio.Event()

        async def fail():
            raise RuntimeError("session failed")

        async def finish_later():
            await asyncio.sleep(0.01)
            settled.set()

        tasks = [asyncio.create_task(fail()), asyncio.create_task(finish_later())]
        errors = await _settle_session_tasks(tasks)

        assert settled.is_set()
        assert all(task.done() for task in tasks)
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)

    asyncio.run(run())


def test_pixel_dtype_switch():
    """data.pixel_dtype: None keeps the processor's fp32 pixel tensors, bf16 casts them; grids and seqlens stay as
    they are."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf
    from transformers import BatchFeature

    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

    pixels = torch.randn(2048, 1536)
    grid = torch.tensor([[1, 32, 32], [1, 32, 32]])

    def processor(text, images=None, videos=None, audio=None, return_tensors="pt", **kwargs):
        return BatchFeature(
            {"pixel_values": pixels.clone(), "image_grid_thw": grid.clone(), "input_ids": torch.tensor([[1]])}
        )

    processor.image_token_id, processor.video_token_id = 151655, None
    output = SimpleNamespace(multi_modal_data={"images": [object(), object()]}, mm_processor_kwargs=None)

    def compute(pixel_dtype):
        # a real worker instance with the attributes __init__ sets, so a wrong attribute in the method fails here
        worker = AgentLoopWorker.__new__(AgentLoopWorker)
        worker.config = OmegaConf.create({"data": {"pixel_dtype": pixel_dtype}})
        worker.processor, worker.tokenizer, worker.mm_processor_kwargs = (
            processor,
            SimpleNamespace(decode=lambda ids, **kw: "x"),
            {},
        )
        return worker._compute_multi_modal_inputs(output, torch.tensor([[1, 151655, 151655, 2]]))

    out = compute(None)  # the default: the processor's dtype
    assert out["pixel_values"].dtype == torch.float32 and torch.equal(out["pixel_values"], pixels)
    out = compute("bf16")
    assert out["pixel_values"].dtype == torch.bfloat16 and torch.equal(
        out["pixel_values"].float(), pixels.to(torch.bfloat16).float()
    )
    assert out["image_grid_thw"].dtype == torch.int64 and torch.equal(out["image_grid_thw"], grid)
    assert torch.equal(out["images_seqlens"], torch.tensor([1024, 1024])) and "input_ids" not in out


def test_a_restored_group_runs_only_its_unfinished_sessions(monkeypatch):
    """A row with __unfinished_session_ids__ (a group restored from a checkpoint) runs exactly those sessions; a row
    without runs rollout.n of them; each group then reports finished."""
    from omegaconf import OmegaConf
    from tensordict import TensorDict

    from verl.trainer.ppo.v1 import agent_loop_tq
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
    from verl.utils import tensordict_utils as tu

    statuses, sessions = [], []

    async def async_kv_put(*, key, partition_id, tag):
        statuses.append((key, tag["status"]))

    async def run_agent_loop(sampling_params, *, trajectory, trace, session_id, **prompt):
        sessions.append((prompt["uid"], prompt["global_steps"], session_id))

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", async_kv_put)
    worker_class = AgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = worker_class.__new__(worker_class)
    worker.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "n": 4,
                    "val_kwargs": {"n": 1},
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "calculate_log_probs": False,
                    "topk_log_probs": 0,
                    "agent": {"default_agent_loop": "tool_agent"},
                }
            }
        }
    )
    worker.background_tasks = set()
    worker._run_agent_loop = run_agent_loop
    restored = TensorDict({"index": torch.tensor([0, 1])}, batch_size=2)
    tu.assign_non_tensor_stack(restored, "uid", ["a", "b"])
    tu.assign_non_tensor_stack(restored, "__unfinished_session_ids__", [[1, 3], [0]])
    tu.assign_non_tensor_data(restored, "global_steps", 5)
    fresh = TensorDict({"index": torch.tensor([2])}, batch_size=1)
    tu.assign_non_tensor_stack(fresh, "uid", ["c"])
    tu.assign_non_tensor_data(fresh, "global_steps", 7)

    async def run():
        for batch in (restored, fresh):
            await worker.generate_sequences(batch)
        await asyncio.gather(*worker.background_tasks)

    asyncio.run(run())

    assert sorted(sessions) == [("a", 5, 1), ("a", 5, 3), ("b", 5, 0)] + [("c", 7, i) for i in range(4)]
    assert sorted(statuses) == sorted([(uid, "running") for uid in "abc"] + [(uid, "finished") for uid in "abc"])


def test_cancel_background_tasks_returns_after_the_running_sessions_cleaned_up(monkeypatch):
    """Cancelling a worker's background tasks cancels every session of its running groups and returns their number, only
    after the sessions' cleanup; the cancelled groups publish no terminal status."""
    from omegaconf import OmegaConf
    from tensordict import TensorDict

    from verl.trainer.ppo.v1 import agent_loop_tq
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
    from verl.utils import tensordict_utils as tu

    statuses, running, cleaned = [], [], []

    async def async_kv_put(*, key, partition_id, tag):
        statuses.append((key, tag["status"]))

    async def run_agent_loop(sampling_params, *, trajectory, trace, session_id, **prompt):
        running.append((prompt["uid"], session_id))
        try:
            await asyncio.Event().wait()  # a session that only a cancellation ends
        finally:
            await asyncio.sleep(0.01)  # a cleanup that takes a while, as closing an environment does
            cleaned.append((prompt["uid"], session_id))

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", async_kv_put)
    worker_class = AgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = worker_class.__new__(worker_class)
    worker.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "n": 2,
                    "val_kwargs": {"n": 1},
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "calculate_log_probs": False,
                    "topk_log_probs": 0,
                    "agent": {"default_agent_loop": "tool_agent"},
                }
            }
        }
    )
    worker.background_tasks = set()
    worker._run_agent_loop = run_agent_loop
    batch = TensorDict({"index": torch.tensor([0, 1])}, batch_size=2)
    tu.assign_non_tensor_stack(batch, "uid", ["a", "b"])
    tu.assign_non_tensor_data(batch, "global_steps", 5)

    async def run():
        await worker.generate_sequences(batch)
        while len(running) < 4:
            await asyncio.sleep(0)
        cancelled_groups = await worker.cancel_background_tasks()
        return cancelled_groups, sorted(cleaned)

    cancelled_groups, cleaned_at_return = asyncio.run(run())

    sessions = [(uid, session_id) for uid in "ab" for session_id in range(2)]
    assert cancelled_groups == 2
    assert sorted(running) == sessions
    assert cleaned_at_return == sessions
    assert sorted(statuses) == [("a", "running"), ("b", "running")]
