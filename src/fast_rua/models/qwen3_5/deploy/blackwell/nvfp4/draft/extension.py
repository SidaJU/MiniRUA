from fast_rua.models.qwen3_5.cuda_extension import CudaExtension


class BlackwellNvfp4DraftExtension(CudaExtension):
    """The DFlash 2 draft's proposal megakernel of blackwell/nvfp4/draft/csrc/ as
    torch.ops.fast_rua_deploy_blackwell_nvfp4_draft, built at first use."""

    OP_NAMESPACE = "fast_rua_deploy_blackwell_nvfp4_draft"
    # no fast math: the kernel reproduces the lowerings of vLLM's kernels (div.full, ex2.approx, rsqrt.approx)
    CUDA_FLAGS = ("-O3", "-std=c++17", "-lineinfo")
    LINK_FLAGS = ()
