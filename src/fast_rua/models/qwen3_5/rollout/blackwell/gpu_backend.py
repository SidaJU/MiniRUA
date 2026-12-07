from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.v1.attention.backends.registry import AttentionBackendEnum, MambaAttentionBackendEnum, register_backend

from fast_rua.models.qwen3_5.gpu_backend import VllmGpuBackend
from fast_rua.models.qwen3_5.gpu_generation import GpuGeneration
from fast_rua.models.qwen3_5.rollout.blackwell.attention import BlackwellFlashInferBackend, DecodeSplit
from fast_rua.models.qwen3_5.rollout.blackwell.cudagraph import BlackwellMixedStepGraphs
from fast_rua.models.qwen3_5.rollout.blackwell.extension import BlackwellExtension
from fast_rua.models.qwen3_5.rollout.blackwell.gdn import BlackwellGDNAttention, BlackwellGDNBackend
from fast_rua.models.qwen3_5.rollout.blackwell.gemm import GemmTableLinearMethod
from fast_rua.models.qwen3_5.rollout.blackwell.model import TP_SIZE, BlackwellQwen3_5ForConditionalGeneration
from fast_rua.models.qwen3_5.rollout.blackwell.sampler import BlackwellSampler
from fast_rua.models.qwen3_5.rollout.mamba_copy import MambaCopy
from fast_rua.models.qwen3_5.rollout.prompt_tail_copy import PromptTailCopy


class BlackwellRolloutGpuBackend(VllmGpuBackend):
    """vLLM classes and patches for the replicas of a Qwen3.5 model on datacenter Blackwell at TP2: the Gated
    DeltaNet's own kernels, an fp32 residual stream with fused all-reduces, mixed steps as CUDA graphs, the GEMM
    table, the fused sampler."""

    generation = GpuGeneration.DATACENTER_BLACKWELL
    tensor_parallel_size = TP_SIZE
    model_cls = BlackwellQwen3_5ForConditionalGeneration

    @classmethod
    def configure(cls, compilation_config: dict, max_num_seqs: int, max_num_batched_tokens: int) -> None:
        BlackwellMixedStepGraphs.configure(compilation_config, max_num_seqs, max_num_batched_tokens)

    @classmethod
    def install(cls, vllm_config) -> None:
        BlackwellExtension.load()
        GemmTableLinearMethod.load_table()

        # through vLLM's extension points (the model by Fast-RUA's vLLM plugin, Qwen3_5RolloutKernels.register): the GDN layer,
        # its metadata builder and the attention backend
        QwenGatedDeltaNetAttention.register_oot(BlackwellGDNAttention)
        register_backend(MambaAttentionBackendEnum.GDN_ATTN, is_mamba=True)(BlackwellGDNBackend)
        register_backend(AttentionBackendEnum.FLASHINFER)(BlackwellFlashInferBackend)

        # patches of what vLLM offers no extension point for
        MambaCopy.install()
        DecodeSplit.install()
        BlackwellSampler.install()
        PromptTailCopy.install(vllm_config)
