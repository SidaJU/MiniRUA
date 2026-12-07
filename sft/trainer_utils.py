"""Multimodal full-language-model SFT, assistant-only loss, ZeRO-3, intact episodes."""
import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainerCallback, TrainingArguments


def assistant_spans(ids, tokenizer):
    start_id = tokenizer.convert_tokens_to_ids('<|im_start|>')
    end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    header = tokenizer.encode('assistant\n', add_special_tokens=False)
    tokens = ids.tolist()
    spans = []
    for i, token in enumerate(tokens):
        if token == start_id and tokens[i + 1:i + 1 + len(header)] == header:
            start = i + 1 + len(header)
            end = tokens.index(end_id, start) + 1
            spans.append((start, end))
    return spans


class Episodes(Dataset):
    def __init__(self, path, processor, max_length):
        self.rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        self.processor, self.max_length = processor, max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        images = []
        for path in row['images']:
            with Image.open(path) as image:
                images.append(image.convert('RGB'))
        text = self.processor.apply_chat_template(
            row['messages'], tokenize=False, add_generation_prompt=False, reasoning_effort='low',
        )
        encoded = dict(self.processor(text=[text], images=images, return_tensors='pt', padding=False))
        ids = encoded['input_ids'][0]
        assert len(ids) == row['meta']['tokens'], (row['id'], len(ids), row['meta']['tokens'])
        assert len(ids) <= self.max_length, (row['id'], len(ids), self.max_length)
        labels = torch.full_like(encoded['input_ids'], -100)
        spans = assistant_spans(ids, self.processor.tokenizer)
        assert len(spans) == row['meta']['assistant_turns'], row['id']
        for start, end in spans:
            labels[0, start:end] = ids[start:end]
        assert (labels[:, 1:] != -100).any()
        encoded['labels'] = labels
        return encoded


def collate(batch):
    assert len(batch) == 1, 'Selective token projection requires batch size 1 per GPU.'
    return batch[0]


class Metrics(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            with (Path(args.output_dir) / 'metrics.jsonl').open('a') as output:
                output.write(json.dumps({'step': state.global_step, **logs}) + '\n')


class AssistantTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop('labels')[0, 1:]
        positions = torch.nonzero(labels != -100, as_tuple=False).flatten()
        outputs = model(**inputs, use_cache=False, logits_to_keep=positions)
        targets = labels[positions]
        logits = outputs.logits[0]
        # Checkpoint small CE chunks instead of retaining a full T x 248320 fp32 tensor.
        def cross_entropy(values, target):
            return torch.nn.functional.cross_entropy(values.float(), target, reduction='sum')
        loss = sum(checkpoint(cross_entropy, logits[i:i + 128], targets[i:i + 128], use_reentrant=False)
                   for i in range(0, len(targets), 128))
        if num_items_in_batch is not None:
            loss = loss * self.accelerator.num_processes / num_items_in_batch
        else:
            loss = loss / len(targets)
        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deepspeed', required=True)
    parser.add_argument('--epochs', type=float, default=3)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=1)
    parser.add_argument('--save-steps', type=int, default=10)
    parser.add_argument('--save-total-limit', type=int, default=2,
                        help='Maximum checkpoints to retain; 0 retains all checkpoints.')
    parser.add_argument('--max-length', type=int, default=65536)
    parser.add_argument('--activation-offload', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', default=None)
    args = parser.parse_args()
    if args.gradient_accumulation_steps < 1:
        parser.error('--gradient-accumulation-steps must be positive')
    if args.save_steps < 1 or args.save_total_limit < 0:
        parser.error('--save-steps must be positive and --save-total-limit must be nonnegative')
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(args.data / 'processor', local_files_only=True)
    train = Episodes(args.data / 'train.jsonl', processor, args.max_length)
    validation = Episodes(args.data / 'validation.jsonl', processor, args.max_length)
    if args.dry_run:
        for dataset in (train, validation):
            for index in (0, len(dataset) - 1):
                batch = dataset[index]
                print(json.dumps({'id': dataset.rows[index]['id'],
                                  'shapes': {k: list(v.shape) for k, v in batch.items()},
                                  'supervised_tokens': (batch['labels'] != -100).sum().item()}), flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    # Instantiate TrainingArguments first so model loading uses ZeRO-3 partitioning.
    training = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False, 'offload': args.activation_offload},
        deepspeed=args.deepspeed, lr_scheduler_type='cosine', warmup_steps=5,
        weight_decay=0.01, max_grad_norm=1.0, logging_steps=1,
        save_strategy='steps', save_steps=args.save_steps, save_total_limit=args.save_total_limit or None,
        eval_strategy='epoch', prediction_loss_only=True,
        remove_unused_columns=False, dataloader_num_workers=1,
        dataloader_prefetch_factor=1, dataloader_pin_memory=True,
        train_sampling_strategy='sequential', average_tokens_across_devices=True,
        report_to='none', seed=42, data_seed=42,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa',
    )
    for name, parameter in model.named_parameters():
        if 'visual' in name or 'vision' in name:
            parameter.requires_grad_(False)
    model.config.use_cache = False
    trainer = AssistantTrainer(model=model, args=training, train_dataset=train,
                               eval_dataset=validation, data_collator=collate,
                               processing_class=processor, callbacks=[Metrics()])
    trainer.model_accepts_loss_kwargs = True
    if trainer.is_world_process_zero():
        processor.save_pretrained(args.output)
        (args.output / 'run_config.json').write_text(json.dumps({
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'freeze_vision': True, 'world_size': training.world_size,
            'train_episodes': len(train), 'validation_episodes': len(validation),
            'training_arguments': training.to_dict(),
        }, indent=2))
    result = trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(args.output / 'final'))
    trainer.save_metrics('train', result.metrics)
    if trainer.is_world_process_zero():
        processor.save_pretrained(args.output / 'final')
        (args.output / 'COMPLETED').write_text('Training and final model export completed.\n')


if __name__ == '__main__':
    main()
