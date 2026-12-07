"""FSDP2 Flash-Next with one complete trajectory per microbatch (no packed/SP mixing)."""
import torch
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

from fast_rua.trainer.engine import PearFSDPEngine, StreamedAdamW
from fast_rua.models.qwen4_exp.model import build_model
from verl.utils import tensordict_utils as tu
from verl.utils.activation_offload import enable_activation_offloading
from verl.utils.fsdp_utils import fsdp2_load_full_state_dict
from verl.utils.torch_dtypes import PrecisionType
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead


class FlashNextFSDPEngine(PearFSDPEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.engine_config.strategy != 'fsdp2':
            raise ValueError('Flash-Next requires the FSDP2 backend')
        if self.use_remove_padding or self.ulysses_sequence_parallel_size != 1:
            raise ValueError('Flash-Next requires unpacked sequences and SP=1 to preserve QSA/PLE boundaries')
        self.support_fused_score_centering = True

    def _build_module(self):
        module = build_model(self.model_config.hf_config, self.model_config.local_path,
                             PrecisionType.to_dtype(self.engine_config.model_dtype), torch.distributed.get_rank())
        if self.model_config.enable_gradient_checkpointing:
            module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        return module

    def _build_fsdp_module(self, module):
        mp = self.engine_config.mixed_precision or {}
        dtype = PrecisionType.to_dtype(mp.get('param_dtype','bf16'))
        self._autocast_dtype = dtype
        self.scaler = None
        kwargs = dict(mesh=self.device_mesh, mp_policy=MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32),
                      reshard_after_forward=True)
        full_state = module.state_dict()
        # Children first: n-gram tables inside decoder layer 1 must be individually
        # sharded before that layer is wrapped, or its gather includes all 128 tables.
        for name, child in reversed(list(module.named_modules())):
            if isinstance(child, torch.nn.Embedding) or type(child).__name__ in (
                'Qwen4ExpTextDecoderLayer', 'Qwen4ExpVisionBlock') or name == 'lm_head':
                fully_shard(child, **kwargs)
        fully_shard(module, **kwargs)
        fsdp2_load_full_state_dict(module, full_state, self.device_mesh)
        if self.model_config.enable_activation_offload:
            enable_activation_offloading(module, 'fsdp2', self.model_config.enable_gradient_checkpointing)
        return module

    def _build_model_optimizer(self):
        super()._build_model_optimizer()
        if self.engine_config.optimizer_offload_step:
            self.streamed_adamw = StreamedAdamW(self.optimizer)

    def prepare_model_inputs(self, micro_batch):
        if micro_batch.batch_size[0] != 1:
            raise ValueError('Flash-Next requires microbatch size 1; configure use_dynamic_bsz=false')
        inputs, args = FSDPEngineWithLMHead.prepare_model_inputs(self, micro_batch)
        if tu.get_non_tensor_data(micro_batch, 'score_centering', default=False):
            inputs['head_ids'] = micro_batch['rollout_topk_ids'].values().unsqueeze(0)
        # Explicit labels also avoid rolling padding or model-side relabeling.
        inputs['shift_labels'] = args['input_ids_rmpad_rolled'].unsqueeze(0)
        return inputs, args

    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        result = FSDPEngineWithLMHead.prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func)
        if tu.get_non_tensor_data(micro_batch, 'score_centering', default=False):
            aux = logits_processor_func(train_head_log_probs=output.head_log_probs, data=micro_batch)
            offsets = micro_batch['input_ids'].offsets()
            for key, value in aux.items():
                result[key] = torch.nested.nested_tensor_from_jagged(value.squeeze(0), offsets)
        return result
