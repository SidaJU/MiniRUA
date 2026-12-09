# MiniRUA local machine settings. Git-ignored.
MINIRUA_ROOT=/pfs/slfan/SIDAZHU/MiniRUA
export MINIRUA_ROOT

export SAM3_PYTHON="$MINIRUA_ROOT/work/envs/harness/bin/python"
export SAM3_CHECKPOINT_PATH="$MINIRUA_ROOT/work/models/sam3/sam3.pt"

export RUA_HARNESS_PYTHON="$MINIRUA_ROOT/work/envs/harness/bin/python"
export RUA_HARNESS_LIBERO_PYTHON="$MINIRUA_ROOT/work/envs/libero/bin/python"
export LIBERO_CONFIG_PATH="$MINIRUA_ROOT/work/envs/libero/etc/libero"
export LIBERO_MESA_DIR="$MINIRUA_ROOT/work/envs/mesa"
MINIRUA_SITE=/pfs/slfan/SIDAZHU/MiniRUA/work/envs/server/lib/python3.12/site-packages
export LD_LIBRARY_PATH="$MINIRUA_SITE/nvidia/cu13/lib:$MINIRUA_SITE/torch/lib:$MINIRUA_SITE/nvidia/cuda_runtime/lib:$LIBERO_MESA_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# vLLM 0.26 wheel C-extension needs cu13 libs + torch libs on LD_LIBRARY_PATH
# flashinfer-cubin (official 0.6.16.post3) intentionally differs from flashinfer-python; bypass the check
export FLASHINFER_DISABLE_VERSION_CHECK=1
export FLASHINFER_NO_DOWNLOAD=1

export OPENAI_API_KEY=dummy
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1

mkdir -p "$MINIRUA_ROOT/work/tmp"
export TMPDIR="$MINIRUA_ROOT/work/tmp"

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
