"""Expose the fused collectives' local epochs to vLLM's level-2 buffer backup."""


def register_sleep_buffers(model, all_reduce, logits_gather):
    # These ordinary CUDA tensors are allocated inside the model's `weights`
    # CuMem pool. Unlike the symmetric-memory receive buffers and peer flags,
    # they are discarded by level-2 sleep. Restore their *values*, at the same
    # addresses, so captured graphs and C++ kernel pointers remain valid and
    # local epochs remain consistent with the peer flags that survived sleep.
    # Nonpersistent buffers are excluded from actor checkpoints/weight loading.
    model.register_buffer("_pear_all_reduce_counters", all_reduce.counters, persistent=False)
    model.register_buffer("_pear_logits_gather_epochs", logits_gather.epochs, persistent=False)


def check_sleep_buffers(model, all_reduce, logits_gather):
    buffers = dict(model.named_buffers())
    for name, tensor in (
        ("_pear_all_reduce_counters", all_reduce.counters),
        ("_pear_logits_gather_epochs", logits_gather.epochs),
    ):
        if buffers.get(name) is not tensor:
            raise RuntimeError(f"Blackwell sleep state {name} is not registered by reference")
