"""Preserve the SFT checkpoint's sharded n-gram tables during FSDP training."""
import json
from pathlib import Path
from types import MethodType

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
from transformers import AutoModelForImageTextToText

from fast_rua.models.qwen3_5.trainer.forward_with_torch_backend import ForwardWithTorchBackend
from fast_rua.models.qwen3_5.trainer.head import Fp32Head
from fast_rua.models.qwen4_exp.qsa import use_training_qsa


class NGramShards(nn.Module):
    def __init__(self, rows, width, parts, dtype):
        super().__init__()
        if rows % parts:
            raise ValueError('N-gram rows must divide evenly into checkpoint shards')
        self.rows_per_shard = rows // parts
        for i in range(parts):
            self.add_module(f'shard_{i}', nn.Embedding(self.rows_per_shard, width, device='meta', dtype=dtype))
        self.register_buffer('weight', torch.empty(0), persistent=False)

    def forward(self, ids):
        flat = ids.flatten()
        shard = flat // self.rows_per_shard
        order = shard.argsort()
        counts = shard.bincount(minlength=len(self._modules)).tolist()
        local = (flat[order] % self.rows_per_shard).split(counts)
        # Every FSDP rank visits every table in the same order, even empty lookups.
        values = torch.cat([table(indices) for table, indices in zip(self.children(), local)])
        return torch.empty_like(values).index_copy_(0, order, values).reshape(*ids.shape, -1)


def build_model(config, path, dtype, rank):
    if config.model_type != 'qwen4_exp':
        raise ValueError('This loader only supports Qwen4Exp checkpoints')
    config.use_cache = False
    config._attn_implementation = 'sdpa'
    config.text_config._attn_implementation = 'sdpa'
    config.vision_config._attn_implementation = 'sdpa'
    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(config, dtype=dtype, experts_implementation='grouped_mm')
    for layer_id in config.text_config.ple_layer_ids:
        owner = model.model.language_model.layers[layer_id - 1].ple.ple_embedding
        rows, width = owner.ngram_embedding.weight.shape
        owner.ngram_embedding = NGramShards(rows, width, config.text_config.split_ngram_parts, dtype)
    index = json.loads((Path(path) / 'model.safetensors.index.json').read_text())['weight_map']
    expected = model.state_dict()
    missing = set(expected) - set(index)
    extra = {k for k in index if k not in expected and not k.startswith('mtp.')}
    if missing or extra:
        raise ValueError(f'Checkpoint schema mismatch: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}')
    if rank == 0:
        # Materialize only on rank zero. Keep each n-gram table separate so neither
        # initialization nor rollout sync ever gathers the full ~95 GiB embedding.
        from accelerate.utils import set_module_tensor_to_device
        by_file = {}
        for name in expected:
            by_file.setdefault(index[name], []).append(name)
        for filename, names in sorted(by_file.items()):
            with safe_open(Path(path) / filename, framework='pt', device='cpu') as source:
                for name in names:
                    tensor = source.get_tensor(name)
                    if tensor.shape != expected[name].shape:
                        raise ValueError(f'Checkpoint shape mismatch: {name}')
                    set_module_tensor_to_device(model, name, 'cpu', value=tensor, dtype=dtype)
            print(f'Flash-Next loaded {filename}', flush=True)
    model._weight_conversions = []
    use_training_qsa(model)
    # The generic fp32 chunked head is architecture independent; no Qwen3.5
    # attention, residual, MoE, or vision kernel is installed on Flash-Next.
    Fp32Head.install(model.lm_head)
    model.forward = MethodType(ForwardWithTorchBackend.forward, model)
    return model
