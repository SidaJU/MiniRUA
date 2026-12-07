# shellcheck shell=bash
# Sourced by the cloud launcher. Native runtime/JIT and RDMA userspace dependencies;
# never replaces a host driver. Python environments and weights stay on shared storage.
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_IB_TIMEOUT=${NCCL_IB_TIMEOUT:-31}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export WANDB_MODE=${WANDB_MODE:-offline}

fast_rua_has_verbs() {
  # Consume all output: grep -q can SIGPIPE ldconfig under pipefail.
  ldconfig -p 2>/dev/null | grep 'libibverbs.so.1' >/dev/null
}
fast_rua_has_bootstrap_tools() {
  command -v curl >/dev/null && command -v gcc >/dev/null && command -v g++ >/dev/null && command -v make >/dev/null && command -v numactl >/dev/null && command -v git >/dev/null && command -v ss >/dev/null
}
fast_rua_packages=()
if ! fast_rua_has_verbs; then
  fast_rua_packages+=(rdma-core libibverbs1 ibverbs-providers infiniband-diags perftest)
fi
if ! command -v ibv_devinfo >/dev/null; then
  # ibv_devinfo is shipped separately from rdma-core and infiniband-diags.
  fast_rua_packages+=(ibverbs-utils)
fi
for fast_rua_tool in curl gcc g++ make numactl git; do
  if ! command -v "$fast_rua_tool" >/dev/null; then fast_rua_packages+=("$fast_rua_tool"); fi
done
if ! command -v ss >/dev/null; then
  fast_rua_packages+=(iproute2)
fi
if [[ ${#fast_rua_packages[@]} -gt 0 && ${SKIP_RDMA_DEPS_INSTALL:-0} != 1 ]]; then
  if [[ $(id -u) == 0 ]] && command -v apt-get >/dev/null; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates "${fast_rua_packages[@]}"
  else
    echo 'RDMA dependencies missing: install rdma-core/libibverbs1/ibverbs-providers/ibverbs-utils in the cloud image.' >&2
  fi
fi
unset fast_rua_packages fast_rua_tool
if ! fast_rua_has_bootstrap_tools; then
  echo 'Cloud image needs curl, gcc/g++/make, numactl, git and iproute2 (ss); install them or allow dependency installation.' >&2
  return 1
fi
if [[ -n ${CLOUD_RDMA_DEVICE:-} ]]; then
  export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
  export NCCL_IB_HCA=${NCCL_IB_HCA:-${CLOUD_RDMA_DEVICE}:1}
  export NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-3}
  export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
fi
if [[ ${REQUIRE_RDMA:-1} == 1 && ${NCCL_IB_DISABLE:-0} != 1 ]]; then
  if ! command -v ibv_devinfo >/dev/null; then
    echo 'RDMA inspection tool missing: install ibverbs-utils (provides ibv_devinfo).' >&2
    return 1
  fi
  if ! fast_rua_has_verbs || [[ ! -d /dev/infiniband ]]; then
    echo 'RDMA unavailable: require libibverbs.so.1 and cloud-mounted /dev/infiniband. Set REQUIRE_RDMA=0 only to allow TCP fallback.' >&2
    return 1
  fi
  printf 'RDMA inspection tool: %s\n' "$(command -v ibv_devinfo)"
  if ! ibv_devinfo -l; then
    echo 'Cannot enumerate RDMA devices; check ibverbs providers and the cloud RDMA device mount.' >&2
    return 1
  fi
fi
printf 'NCCL: IB_DISABLE=%s HCA=%s GID_INDEX=%s SOCKET_IFNAME=%s\n' \
  "${NCCL_IB_DISABLE:-auto}" "${NCCL_IB_HCA:-auto}" "${NCCL_IB_GID_INDEX:-auto}" "${NCCL_SOCKET_IFNAME:-auto}"
