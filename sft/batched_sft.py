"""Batch multimodal decisions while retaining separate global token means for both sources.

Used for multi-row micro-batching (`--micro-batch 2` or `4`) when fine-tuning smaller
Qwen3.5 backbones (e.g., Qwen3.5-4B / Qwen3.5-9B) with 50:50 robot-action + VQA co-training.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration as QwenBase


class Qwen3_5ForConditionalGeneration(QwenBase):
    def forward(self, *args, supervised_labels=None, source_ids=None, **kwargs):
        if supervised_labels is None:
            return super().forward(*args, **kwargs)
        outputs = self.model(*args, **kwargs, use_cache=False, return_dict=True)
        labels = supervised_labels[:, 1:]
        batch_ids, pos = torch.where(labels != -100)
        hidden = outputs.last_hidden_state[batch_ids, pos]
        targets = labels[batch_ids, pos]
        sources = source_ids[batch_ids]

        def chunk_loss(h, y, src):
            logits = self.lm_head(h)
            ce = F.cross_entropy(logits.float(), y, reduction='none')
            return torch.stack([(ce * (src == i)).sum() for i in (0, 1)])

        parts = [checkpoint(chunk_loss, hidden[i:i + 128], targets[i:i + 128], sources[i:i + 128],
                            use_reentrant=False) for i in range(0, len(targets), 128)]
        return torch.stack(parts).sum(0)


def make_collator(pad_token_id):
    def collate(rows):
        has_source = 'loss_source' in rows[0]
        if not has_source and len(rows) == 1:
            return rows[0]
        lengths = [row['input_ids'].shape[1] for row in rows]
        width = max(lengths)
        batch = {}
        for key, pad in [('input_ids', pad_token_id), ('labels', -100), ('attention_mask', 0),
                         ('mm_token_type_ids', 0)]:
            batch[key] = torch.cat([F.pad(row[key], (0, width - n), value=pad) for row, n in zip(rows, lengths)])
        for key in ('pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw'):
            pieces = [row[key] for row in rows if key in row]
            if pieces:
                batch[key] = torch.cat(pieces)
        unexpected = set().union(*(row.keys() for row in rows)) - batch.keys() - {'loss_source'}
        if unexpected:
            raise ValueError(f'Unexpected processor fields: {unexpected}')
        if has_source:
            batch['loss_source'] = torch.tensor([row['loss_source'] for row in rows], dtype=torch.long)
        return batch
    return collate


class MixedBatchLoss:
    def _get_num_items_in_batch(self, batch_samples, device):
        if not batch_samples or 'loss_source' not in batch_samples[0]:
            return super()._get_num_items_in_batch(batch_samples, device)
        counts = torch.zeros(2, dtype=torch.long, device=device)
        for batch in batch_samples:
            n = batch['labels'][:, 1:].ne(-100).sum(dim=1).to(device)
            counts.scatter_add_(0, batch['loss_source'].to(device), n)
        counts = self.accelerator.gather(counts).reshape(-1, 2).sum(0)
        if (counts == 0).any():
            raise ValueError('Each optimizer update must include both sources')
        return counts

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if 'loss_source' not in inputs:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        batch = dict(inputs)
        labels = batch.pop('labels')
        sources = batch.pop('loss_source')
        totals = model(**batch, supervised_labels=labels, source_ids=sources)
        scaled = totals * self.accelerator.num_processes / num_items_in_batch
        if not hasattr(self, '_cotrain_loss_log'):
            self._cotrain_loss_log = scaled.detach().new_zeros(2)
            self._cotrain_loss_log_step = self.state.global_step
        self._cotrain_loss_log += scaled.detach()
        loss = 0.5 * scaled.sum()
        return (loss, {'loss': loss}) if return_outputs else loss
