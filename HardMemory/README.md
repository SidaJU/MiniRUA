# HardMemory

Standalone custom long-horizon memory stress benchmark for **MiniRUA**, completely isolated from `harness/` and `LIBERO` source files (zero modifications to existing code).

## Tasks

### `hm_swap_soup_sauce` (built on `libero_10_t7` / `LIVING_ROOM_SCENE1`)
- **Instruction**: *"Swap the positions of the alphabet soup and the tomato sauce: first move the alphabet soup aside to an empty spot on the table, then place the tomato sauce at the alphabet soup's original position, and finally place the alphabet soup at the tomato sauce's original position."*
- **Horizon**: `1000` control steps (vs `520` in original `libero_10_t7`).
- **Evaluator (`SwapEvaluator` in `tasks.py`)**:
  - `stage_1_soup_moved_aside`: `alphabet_soup_1` moves `>= 0.07 m` (XY) away from its initial arm-frame pose (latched).
  - `stage_2_sauce_at_soup_init`: `tomato_sauce_1` within `0.06 m` XY and `0.04 m` Z of `alphabet_soup_1`'s initial pose.
  - `stage_3_soup_at_sauce_init`: `alphabet_soup_1` within `0.06 m` XY and `0.04 m` Z of `tomato_sauce_1`'s initial pose.
  - `released`: gripper released (opening `>= 0.05 m` or `>= 0.06 m` away from both cans).
  - `success`: all conditions hold continuously for `5` control steps. The original `libero_10_t7` basket predicate is **never** called.

## CPU Verification

```bash
source /pfs/slfan/SIDAZHU/MiniRUA/harness/config/env.sh
CUDA_VISIBLE_DEVICES="" RUA_HARNESS_CPU_RENDER=1 \
LD_LIBRARY_PATH=/pfs/slfan/SIDAZHU/MiniRUA/work/envs/mesa/lib \
__EGL_VENDOR_LIBRARY_FILENAMES=/pfs/slfan/SIDAZHU/MiniRUA/work/envs/mesa/share/glvnd/egl_vendor.d/50_mesa.json \
LIBGL_DRIVERS_PATH=/pfs/slfan/SIDAZHU/MiniRUA/work/envs/mesa/lib/dri \
GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 \
PYTHONPATH=/pfs/slfan/SIDAZHU/MiniRUA:/pfs/slfan/SIDAZHU/MiniRUA/harness/src \
/pfs/slfan/SIDAZHU/MiniRUA/work/envs/libero/bin/python /pfs/slfan/SIDAZHU/MiniRUA/HardMemory/verify_task.py
```

## Run One Episode

```bash
source /pfs/slfan/SIDAZHU/MiniRUA/harness/config/env.sh
CUDA_VISIBLE_DEVICES="" RUA_HARNESS_CPU_RENDER=1 \
LD_LIBRARY_PATH=/pfs/slfan/SIDAZHU/MiniRUA/work/envs/mesa/lib \
__EGL_VENDOR_LIBRARY_FILENAMES=/pfs/slfan/SIDAZHU/MiniRUA/work/envs/mesa/share/glvnd/egl_vendor.d/50_mesa.json \
LIBGL_DRIVERS_PATH=/pfs/slfan/SIDAZHU/MiniRUA/work/envs/mesa/lib/dri \
GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 \
PYTHONPATH=/pfs/slfan/SIDAZHU/MiniRUA:/pfs/slfan/SIDAZHU/MiniRUA/harness/src \
/pfs/slfan/SIDAZHU/MiniRUA/work/envs/harness/bin/python -m HardMemory.run \
  --task hm_swap_soup_sauce --seed 0 --python /pfs/slfan/SIDAZHU/MiniRUA/work/envs/libero/bin/python \
  --set api_base=<GW_URL> --set model=<MODEL> --set sam3_url=<SAM3_URL> \
  --set depth_source=sim --set memory_mode=dual --set history_turns=2 --set keep_start_pictures=false
```
