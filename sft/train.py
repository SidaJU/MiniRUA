"""Fast-RUA SFT (Qwen3.8-27B and Qwen3.5-4B/9B) with optional 50:50 VQA co-training."""
import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, TrainerCallback, TrainingArguments

from data import Decisions, RandomLengthGroupSampler
from cotrain import CotrainDataset, OneVision
from vqa_distill import TeacherAnswers
from trainer_utils import AssistantTrainer, Metrics, collate


class HalfEpochCheckpoints(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.completed_halves = int(2 * (state.epoch or 0))

    def on_step_end(self, args, state, control, **kwargs):
        completed = int(2 * state.epoch)
        if completed > self.completed_halves:
            control.should_evaluate = True
            control.should_save = True
            self.completed_halves = completed


class DecisionTrainer(AssistantTrainer):
    def _get_num_items_in_batch(self, batch_samples, device):
        if not batch_samples or 'loss_source' not in batch_samples[0]:
            return super()._get_num_items_in_batch(batch_samples, device)
        # One denominator per source over this entire optimizer update, including all
        # microbatches and all data-parallel ranks. Trainer already prefetches the GA window.
        counts = torch.zeros(2, dtype=torch.long, device=device)
        for batch in batch_samples:
            source = batch['loss_source']
            if source not in (0, 1):
                raise ValueError(f'Unknown cotrain loss source: {source}')
            counts[source] += batch['labels'][..., 1:].ne(-100).sum().to(device)
        counts = self.accelerator.gather(counts).reshape(-1, 2).sum(dim=0)
        if (counts == 0).any():
            raise ValueError('Each cotrain optimizer update must contain supervised tokens from both robot-action and VQA teacher; '
                             'increase gradient accumulation when using fewer GPUs.')
        return counts

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        source = inputs.pop('loss_source', None)
        if source is None:
            # Standalone robot-action training and validation keep their existing token mean.
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if source not in (0, 1) or num_items_in_batch is None or num_items_in_batch.shape != (2,):
            raise ValueError('Cotrain loss requires global action/teacher token counts for the optimizer update')
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch[source])
        source_loss = result[0] if return_outputs else result
        if not hasattr(self, '_cotrain_loss_log'):
            self._cotrain_loss_log = source_loss.detach().new_zeros(2)
            self._cotrain_loss_log_step = getattr(getattr(self, 'state', None), 'global_step', 0)
        self._cotrain_loss_log[source] += source_loss.detach()
        # The parent compensates for DP gradient averaging. Do not divide by GA again:
        # each source denominator already covers the complete accumulation window.
        weight = 0.5
        if return_outputs:
            loss, outputs = result
            return weight * loss, outputs
        return weight * result

    def log(self, logs, start_time=None):
        if 'loss' in logs and hasattr(self, '_cotrain_loss_log'):
            steps = self.state.global_step - self._cotrain_loss_log_step
            means = self.accelerator.gather(self._cotrain_loss_log).reshape(-1, 2).mean(dim=0) / steps
            action_loss, teacher_loss = means.tolist()
            logs = dict(logs, loss_action=action_loss, loss_teacher=teacher_loss,
                        loss_action_weighted=.5 * action_loss, loss_teacher_weighted=.5 * teacher_loss)
            self._cotrain_loss_log.zero_()
            self._cotrain_loss_log_step = self.state.global_step
        super().log(logs, start_time)

    def num_examples(self, dataloader):
        if isinstance(dataloader.dataset, CotrainDataset):
            return len(dataloader) * self.args.per_device_train_batch_size * self.accelerator.num_processes
        return super().num_examples(dataloader)

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        group_size = self.args.per_device_train_batch_size * self.accelerator.num_processes
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        if isinstance(dataset, CotrainDataset):
            return dataset.sampler(group_size, seed)
        if self.args.train_sampling_strategy != 'random':
            return super()._get_train_sampler(train_dataset)
        if not isinstance(dataset, Decisions):
            return super()._get_train_sampler(dataset)
        # Each forward pass needs similar lengths across ranks, including when accumulating gradients.
        return RandomLengthGroupSampler(dataset.grouping_lengths, group_size, seed)

    @torch.no_grad()
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        tokens = (inputs['labels'][:, 1:] != -100).sum()
        with self.compute_loss_context_manager():
            mean_loss = self.compute_loss(model, inputs)
        # Trainer gathers one row per decision and removes its distributed tail padding.
        stats = torch.stack((mean_loss.double() * tokens, tokens.double())).reshape(1, 2)
        return None, stats, tokens.reshape(1)


def validation_metrics(prediction):
    nll, tokens = prediction.predictions.sum(axis=0)
    return {'loss': float(nll / tokens), 'supervised_tokens': int(tokens)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--reference-processor', type=Path, default=None,
                        help='Optional reference processor/tokenizer path (defaults to --model)')
    parser.add_argument('--micro-batch', type=int, choices=(1, 2, 4), default=1,
                        help='Per-GPU micro-batch size (1 for 27B; 2 or 4 for Qwen3.5-9B/4B via batched_sft)')
    parser.add_argument('--model-family', choices=('qwen27b',), default='qwen27b')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--train-length-index', type=Path,
                        help='Dataset-specific JSONL with id/total_tokens for train length grouping')
    parser.add_argument('--onevision', type=Path, help='Published teacher answers or a Qwen27B OneVision snapshot')
    parser.add_argument('--teacher-sample-percent', type=int, choices=(25, 50), default=50,
                        help='Teacher share of cotrain samples by row count')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deepspeed', type=Path, required=True)
    parser.add_argument('--epochs', type=float, default=2)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=1)
    parser.add_argument('--activation-offload', action=argparse.BooleanOptionalAction, default=None,
                        help='Offload checkpoint activations to CPU (default: off for Qwen27B)')
    parser.add_argument('--max-length', type=int, default=139264)
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='One optimizer update on real rows, without a checkpoint')
    args = parser.parse_args()
    if args.gradient_accumulation_steps < 1 or args.max_length < 2 or args.lr <= 0 or args.epochs <= 0:
        parser.error('Invalid batch accumulation, context length, learning rate or epoch count')
    activation_offload = bool(args.activation_offload)
    processor_path = args.reference_processor or args.model
    processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True)
    train = Decisions(args.data / 'train.jsonl', processor, args.max_length,
                      length_index=args.train_length_index)
    val = Decisions(args.data / 'val.jsonl', processor, args.max_length)
    general = None
    if args.onevision is not None:
        if (args.onevision / 'answers.index').is_file():
            general = TeacherAnswers(args.onevision, processor, args.max_length)
        else:
            general = OneVision(args.onevision, processor, args.max_length)
    if args.check_data:
        if args.train_length_index is not None:
            print(f'Train length index: {len(train.grouping_lengths)} rows, '
                  f'max {max(train.grouping_lengths)} tokens', flush=True)
        for dataset in (train, val, general):
            if dataset is None:
                continue
            indices = {0, len(dataset) // 2, len(dataset) - 1}
            if isinstance(dataset, TeacherAnswers) and dataset.sampling_pools:
                indices.update(pool[0] for pool in dataset.sampling_pools)
            for index in sorted(indices):
                row, item = dataset.row(index), dataset[index]
                labels = item['labels'][0]
                n = (labels != -100).sum().item()
                print(json.dumps(dict(split=dataset.path.stem, id=row['id'], rows=len(dataset),
                                      images=len(row['images']), length=len(labels), supervised=n,
                                      target_preview=processor.decode(labels[labels != -100][:16]))), flush=True)
        return
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    ds = json.loads(args.deepspeed.read_text())
    # zero.Init consumes concrete batch sizes before Trainer reconciles its config.
    ds['train_micro_batch_size_per_gpu'] = args.micro_batch
    ds['gradient_accumulation_steps'] = args.gradient_accumulation_steps
    ds['train_batch_size'] = int(os.environ['WORLD_SIZE']) * args.micro_batch * args.gradient_accumulation_steps
    ds['gradient_clipping'] = 1.0
    if int(os.environ['RANK']) == 0:
        print(f"Loading {args.model} for {os.environ['WORLD_SIZE']} GPUs, "
              f"micro_batch={args.micro_batch}, global batch {ds['train_batch_size']}, train/val {len(train)}/{len(val)}", flush=True)
        print(f'Gradient checkpointing enabled; activation CPU offload={activation_offload}', flush=True)
        if general is not None:
            print(f'Cotrain by sample count: {100 - args.teacher_sample_percent}% action / '
                  f'{args.teacher_sample_percent}% teacher ({len(general)} eligible conversations)', flush=True)
            print('Cotrain loss: 0.5 * action token mean + 0.5 * teacher token mean '
                  '(normalized across all GPUs and gradient accumulation microbatches)', flush=True)
    if general is not None:
        train = CotrainDataset([train, general], teacher_sample_percent=args.teacher_sample_percent)
    training = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, max_steps=1 if args.smoke else -1,
        learning_rate=args.lr, lr_scheduler_type='cosine', warmup_steps=0 if args.smoke else 0.03,
        per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps, average_tokens_across_devices=True,
        train_sampling_strategy='sequential' if args.smoke else 'random',
        bf16=True, deepspeed=ds, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False, 'offload': activation_offload},
        weight_decay=0.0, max_grad_norm=1.0, logging_steps=1, logging_nan_inf_filter=False,
        # The half-epoch callback schedules evaluation and export on the same update.
        save_strategy='no', save_only_model=True, eval_strategy='no', do_eval=not args.smoke,
        remove_unused_columns=False, dataloader_num_workers=0,
        report_to='none', seed=42, data_seed=42)
    use_batched = args.micro_batch > 1
    if use_batched:
        from batched_sft import MixedBatchLoss, Qwen3_5ForConditionalGeneration as SupervisedQwen, make_collator
        trainer_cls = type('BatchedDecisionTrainer', (MixedBatchLoss, DecisionTrainer), {})
        data_collator = make_collator(processor.tokenizer.pad_token_id)
    else:
        trainer_cls = DecisionTrainer
        data_collator = collate
    if args.model_family == 'qwen27b':
        config = AutoConfig.from_pretrained(args.model, local_files_only=True)
        if config.model_type != 'qwen3_5':
            raise ValueError(f'Expected a Qwen3.5/3.8 dense VLM (qwen3_5), got {config.model_type}')
        model_cls = SupervisedQwen if use_batched else AutoModelForImageTextToText
        model = model_cls.from_pretrained(
            args.model, config=config, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True)
        model.model.visual.requires_grad_(False)
    callbacks = [Metrics()]
    if not args.smoke:
        callbacks.append(HalfEpochCheckpoints())
    trainer = trainer_cls(
        model=model, args=training, train_dataset=train, eval_dataset=val, data_collator=data_collator,
        processing_class=processor, callbacks=callbacks, compute_metrics=validation_metrics,
    )
    trainer.model_accepts_loss_kwargs = True
    if args.smoke:
        weight = model.lm_head.weight
        sample = getattr(weight, 'ds_tensor', weight).detach().view(-1)[:65536]
        before = sample.clone()
    result = trainer.train()
    if args.smoke:
        weight = model.lm_head.weight
        after = getattr(weight, 'ds_tensor', weight).detach().view(-1)[:before.numel()]
        changed = (after != before.to(after.device)).count_nonzero().to(training.device)
        torch.distributed.all_reduce(changed)
        if not changed.item():
            raise RuntimeError('One optimizer step left the sampled output weights unchanged')
        peak = torch.tensor(torch.cuda.max_memory_allocated(), device=training.device)
        torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)
        if trainer.is_world_process_zero():
            print(f'Smoke update changed {changed.item()} sampled lm_head values. '
                  f'Peak allocated memory across ranks: {peak.item() / 2**30:.2f} GiB.', flush=True)
    if not torch.isfinite(torch.tensor(result.training_loss)):
        raise FloatingPointError(f'Nonfinite training loss: {result.training_loss}')
    if not args.smoke:
        last_eval = next((log for log in reversed(trainer.state.log_history) if 'eval_loss' in log), None)
        if last_eval is not None:
            trainer.save_metrics('eval', last_eval)
    trainer.save_metrics('train', result.metrics)


if __name__ == '__main__':
    main()
