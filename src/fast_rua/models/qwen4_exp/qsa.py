"""Vectorized QSA block selection for unpacked, unpadded training sequences."""
import math
from types import MethodType

import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextQSAIndexer, apply_rotary_pos_emb,
)


@torch.no_grad()
def causal_block_mask(self, hidden_states, position_embeddings, attention_mask, past_key_values):
    # Training uses one complete causal sequence per rank; defer all other cases to HF.
    length = hidden_states.shape[1]
    if (past_key_values is not None or hidden_states.shape[0] != 1 or attention_mask.dtype != torch.bool
            or attention_mask.shape != (1, 1, length, length) or not attention_mask[0, 0].diagonal().all()):
        return Qwen4ExpTextQSAIndexer.forward(self, hidden_states, position_embeddings, attention_mask, past_key_values)
    stride = self.compress_ratio
    blocks = length // stride
    qk = self.index_qk_proj(hidden_states)
    q, k = qk.split([self.index_n_heads * self.index_head_dim, self.index_head_dim], dim=-1)
    cos, sin = position_embeddings
    q = self.q_layernorm(q.reshape(1, length, self.index_n_heads, self.index_head_dim))
    q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)[0].float()
    k = k[:, :blocks*stride].reshape(1, blocks, stride, self.index_head_dim).float().mean(2).to(k.dtype)
    k = self.k_layernorm(k)
    k = apply_rotary_pos_emb(k.unsqueeze(2), cos=cos[:, :blocks*stride:stride],
                             sin=sin[:, :blocks*stride:stride], unsqueeze_dim=2)[0, :, 0].float()
    # Visit all parameterized submodules on every ZeRO rank, including short sequences.
    if blocks <= self.block_topk:
        return attention_mask
    mask = torch.empty_like(attention_mask)
    block_ids = torch.arange(blocks, device=k.device)
    positions = torch.arange(length, device=k.device)
    for start in range(0, length, 128):
        stop = min(start + 128, length)
        visible = (positions[start:stop] + 1) // stride
        scores = (q[start:stop] @ k.T).relu_().sum(1) / math.sqrt(self.index_head_dim)
        scores.masked_fill_(block_ids[None, :] >= visible[:, None], -torch.inf)
        values, chosen = scores.topk(self.block_topk + 1, dim=-1)
        chosen = chosen[:, :-1].contiguous()
        # torch.topk breaks exact ties depending on input length. Match the per-query HF call.
        tied = (values[:, -1] == values[:, -2]) & (visible > self.block_topk)
        for i in tied.nonzero().flatten().tolist():
            chosen[i] = scores[i, :visible[i]].topk(self.block_topk).indices
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, chosen, True)
        complete = selected.repeat_interleave(stride, dim=1)
        chunk = mask[0, 0, start:stop]
        chunk.zero_()
        chunk[:, :blocks*stride] = complete
        chunk |= positions[None, :] >= visible[:, None] * stride
        chunk &= attention_mask[0, 0, start:stop]
    return mask


def use_training_qsa(model):
    for module in model.modules():
        if isinstance(module, Qwen4ExpTextQSAIndexer):
            module.forward = MethodType(causal_block_mask, module)
