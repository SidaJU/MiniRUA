# shellcheck shell=bash
# CUDA 13 on older B200 cloud drivers: use the existing shared forward-compatibility
# userspace libraries, without changing the host driver. Newer drivers use their own libraries.
fast_rua_driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')
if [[ ! $fast_rua_driver =~ ^[0-9]+\. ]]; then
  echo "Cannot identify the NVIDIA driver: $fast_rua_driver" >&2
  return 1
fi
if [[ ${fast_rua_driver%%.*} -lt 580 ]]; then
  fast_rua_compat=${CUDA_COMPAT_DIR:-/usr/local/cuda/compat}
  if [[ ! -f $fast_rua_compat/libcuda.so.1 ]]; then
    echo "CUDA 13 needs newer driver libraries; shared compatibility library missing: $fast_rua_compat/libcuda.so.1" >&2
    return 1
  fi
  export LD_LIBRARY_PATH=$fast_rua_compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  echo "CUDA 13 compatibility libraries: $fast_rua_compat (host driver $fast_rua_driver)"
fi
unset fast_rua_driver fast_rua_compat
