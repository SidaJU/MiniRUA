"""Opt-in FSDP2 resume when only the number of HSDP replicas changes.

The shard dimension and its ordering must stay fixed. Checkpoints are read in
place; model weights, Adam moments, scheduler and trainer state are retained.
New ranks reuse the corresponding old replica's RNG state (rank % old world
size), so a resized run is not bitwise equivalent to the original topology.
"""
import json
import logging
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec

from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager

logger = logging.getLogger(__name__)


def rebind_replicas(value, mesh, saved_world_size):
    """Keep local shards intact and bind them to the current replica mesh."""
    if isinstance(value, DTensor):
        old = value.device_mesh
        if (old.ndim != 2 or mesh.ndim != 2 or old.size() != saved_world_size
                or old.size(1) != mesh.size(1) or len(value.placements) != 2
                or not value.placements[0].is_replicate()
                or not (value.placements[1].is_shard() or value.placements[1].is_replicate())
                or old.device_type != mesh.device_type):
            raise ValueError('HSDP resume only supports changing replicas, with unchanged shard width/device')
        if not torch.equal(old.mesh.cpu(), torch.arange(saved_world_size).reshape(old.shape)):
            raise ValueError('Saved HSDP ranks must use contiguous replica-major ordering')
        # Construct directly: from_local would move CPU-offloaded Adam state to GPU.
        spec = DTensorSpec(mesh, value.placements, tensor_meta=value._spec.tensor_meta)
        return DTensor(value.to_local(), spec, requires_grad=value.requires_grad)
    if isinstance(value, dict):
        for key in value:
            value[key] = rebind_replicas(value[key], mesh, saved_world_size)
    elif isinstance(value, list):
        value = [rebind_replicas(v, mesh, saved_world_size) for v in value]
    elif isinstance(value, tuple):
        value = tuple(rebind_replicas(v, mesh, saved_world_size) for v in value)
    return value


class ReplicaResizeCheckpointManager(FSDPCheckpointManager):
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        if local_path is None:
            return
        path = Path(local_path)
        config = json.loads((path / 'fsdp_config.json').read_text())
        saved = config['world_size']
        if saved == self.world_size:
            return super().load_checkpoint(local_path, hdfs_path, del_local_after_load)
        if hdfs_path or del_local_after_load or config['FSDP_version'] != 2:
            raise ValueError('Replica resize requires a local FSDP2 checkpoint with deletion disabled')
        param = next(self.model.parameters())
        if not isinstance(param, DTensor) or param.device_mesh.ndim != 2:
            raise ValueError('Replica resize requires a two-dimensional HSDP model')
        mesh = param.device_mesh
        expected_order = torch.arange(self.world_size).reshape(mesh.shape)
        if (mesh.size() != self.world_size or saved % mesh.size(1)
                or not torch.equal(mesh.mesh.cpu(), expected_order)):
            raise ValueError('Replica resize requires contiguous replica-major ranks and equal shard width')
        shard = mesh.get_local_rank(1)
        logger.warning('HSDP replica resize: %s -> %s ranks, shard width %s, local shard %s',
                       saved, self.world_size, mesh.size(1), shard)
        # A topology-changing continuation writes to a new RUN. Never enroll
        # the source checkpoint in that run's rolling-deletion policy.
        if self.should_load_model:
            state = torch.load(path / f'model_world_size_{saved}_rank_{shard}.pt',
                               map_location='cpu', weights_only=False)
            self.model.load_state_dict(rebind_replicas(state, mesh, saved), strict=True)
            del state
        if self.should_load_optimizer:
            state = torch.load(path / f'optim_world_size_{saved}_rank_{shard}.pt',
                               map_location='cpu', weights_only=False)
            state = rebind_replicas(state, mesh, saved)
            self.optimizer.load_state_dict(self._backfill_optimizer_state(state))
            del state
        if self.should_load_extra:
            source_rank = self.rank % saved
            state = torch.load(path / f'extra_state_world_size_{saved}_rank_{source_rank}.pt',
                               map_location='cpu', weights_only=False)
            if 'rng' in state:
                self.load_rng_state(state['rng'])
            if state['lr_scheduler'] is not None and self.lr_scheduler is not None:
                self.lr_scheduler.load_state_dict(state['lr_scheduler'])
        torch.distributed.barrier()
