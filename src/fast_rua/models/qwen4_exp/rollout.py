"""Compatibility fixes for the native vLLM Flash-Next model (no replacement kernels)."""
from functools import wraps


def install():
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    if getattr(GatedResidual, '_pear_padding_initialized', False):
        return
    original = GatedResidual.__init__

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if self.use_combine and self.pad_size:
            projection = self.input_mix_weight_down_block_inject
            weight = projection.weight
            # The third logical shard is alignment-only, absent from HF/SFT.
            # Fill it through the real loader so strict shard tracking still
            # detects missing down/injection weights (shards 0 and 1).
            padding = weight.new_zeros((self.pad_size, self.hyper_hidden_size))
            weight.weight_loader(weight, padding, 2)

    GatedResidual.__init__ = initialize
    GatedResidual._pear_padding_initialized = True
