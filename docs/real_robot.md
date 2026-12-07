# Real-Robot Deployment (Franka Research 3)

This guide documents **Fast-RUA** deployment on a physical **Franka Research 3 (FR3) + Robotiq 2F-85** manipulator, the **`Fast-RUA-27B-Real`** checkpoint, and the custom-built simulation environments added during its SFT stage for zero-shot sim-to-real transfer.

## `Fast-RUA-27B-Real` Checkpoint & SFT Data Composition

Unlike the pure simulation benchmark checkpoints (`Fast-RUA-27B-SFT` and `Fast-RUA-27B-RL`, used for LIBERO and zero-shot held-out RoboLab-120 evaluation), **`Fast-RUA-27B-Real`** is trained strictly on simulation traces (zero real-world robot demonstrations) while expanding the SFT mixture with **11 custom-built FR3-aligned simulation task families** covering articulated drawers, upright object reorientation, precision insertion, arithmetic reasoning, multi-category sorting, and long-horizon planning.

- **Hugging Face**: [`Haodong082399/Fast-RUA-27B-Real`](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real)
- **ModelScope**: [`haodong123/Fast-RUA-27B-Real`](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-Real)

### SFT Mixture Summary

| Data Source | Episodes | Training Turns | Description |
| :--- | ---: | ---: | :--- |
| **LIBERO** | 1,240 | 8,929 | Multi-suite tabletop manipulation demonstrations across LIBERO tasks |
| **RoboCasa** | 477 | 8,859 | Diverse kitchen manipulation demonstrations |
| **RoboLab (Standard)** | 466 | 10,014 | DROID Franka + Robotiq 2F-85 manipulation tasks aligned with physical FR3 kinematics & dual-view RGB-D cameras |
| **Custom-Built FR3 Simulation Tasks (11 families)** | **170** | **3,525** | Purpose-built articulated, reorientation, reasoning, and long-horizon environments listed below |
| **Total Action SFT** *(+ 50:50 VQA co-training)* | **2,353** | **31,327** | Trained for 2 epochs on `Qwen3.8-27B` with 50:50 VQA co-training |

### Custom-Built Simulation Environments Added in SFT

All 11 custom task families below are constructed in a **DROID Franka / Robotiq 2F-85** simulation setup using the same `rua_harness` 3D perception (`robot.find`, `robot.measure`) and end-effector control APIs used on the real FR3 arm:

| # | Custom Simulation Task Family | Episodes | Turns | Core Capabilities Trained |
| :-: | :--- | ---: | ---: | :--- |
| 1 | **Tower of Hanoi** (`hanoi_three_disks`) | 14 | 904 | Long-horizon 3-disk Hanoi planning, multi-peg state tracking, and centerline-bore peg insertion |
| 2 | **Marker in Mug** (`MarkerInMugTask`) | 16 | 222 | Grasping a horizontal whiteboard marker, pitch-flipping it upright, and inserting it vertically into a mug |
| 3 | **Stand Bottle Upright on Box** (`BottleUprightOnBoxTask`) | 12 | 174 | Picking up a lying bottle, reorienting it upright, and placing it stably onto an elevated box |
| 4 | **Solve Tile Equation** (`RuaSolveEquation` / `RuaVariantSolveEquation`) | 20 | 263 | Reading a tabletop arithmetic equation (e.g., `3 □ 2 = 5`), choosing the missing digit/operator tile, and placing it on the target pad |
| 5 | **Open Drawer** (`RuaDrawerOpenTop` / `RuaVariantOpenDrawer`) | 22 | 172 | Grasping a cabinet drawer handle and pulling the articulated drawer open by at least 8 cm |
| 6 | **Close Drawer** (`RuaDrawerCloseTop` / `RuaVariantCloseDrawer`) | 20 | 165 | Smoothly pushing an open articulated cabinet drawer closed |
| 7 | **Open Drawer, Store Object & Close** (`RuaDrawerStore` / `RuaVariantOpenDrawerStoreClose`) | 22 | 428 | Multi-stage articulated manipulation: open drawer, pick and place a target block inside, and close the drawer |
| 8 | **Language-Conditioned Object Classification** (`RuaClassifyObjectsByLanguage` / `RuaVariantClassifyObjectsByLanguage`) | 16 | 481 | Semantic multi-category sorting of cluttered items (e.g., watches, chocolate bars, peppers) into designated left/middle/right baskets |
| 9 | **Dual-Tower Color Sorting** (`RuaDualColor` / `RuaVariantDualTowerColorSort`) | 18 | 489 | Disassembling two interleaved multi-color block towers and rebuilding color-pure stacks using temporary tabletop staging |
| 10 | **Multi-Block Tower Rearrangement** (`RuaBlockRestore`) | 5 | 123 | Unstacking a 4-block colored tower to extract a lower block, staging intermediate blocks, and restoring the target ordering |
| 11 | **Sort Nesting Dolls by Size** (`RuaSortNestingDollsBySize`) | 5 | 104 | Visual 3D size comparison and arranging five nesting dolls in one row from smallest to largest |

> **Why these environments?** Standard tabletop benchmarks rarely combine articulated cabinet trajectories, low-clearance pitch-flip reorientation (horizontal-to-vertical), visual symbolic reasoning, and 50+ turn sequential planning under FR3 + Robotiq 2F-85 kinematics. Adding these 170 custom simulation episodes closes the capability gap while keeping training 100% in simulation.

---

## Real-World Tasks & Optional Skills (`harness/skills/franka/`)

The repository includes sanitized task skills for the **7 real-world tasks** evaluated in the Fast-RUA paper. Pass any skill via `--task-skill <name>` (or omit `--task-skill` to run free-form instructions):

| Real-World Task | `--task-skill` | Skill File | Description |
| :--- | :--- | :--- | :--- |
| **Handwritten equation** | `write_whiteboard_math` | [`write_whiteboard_math.md`](../harness/skills/franka/write_whiteboard_math.md) | Read a math equation on a tabletop whiteboard, pick up and reorient a marker, and write the numeric answer |
| **Tower of Hanoi** | `hanoi_three_disks` | [`hanoi_three_disks.md`](../harness/skills/franka/hanoi_three_disks.md) | Transfer 3 disks across pegs A → B → C under standard Tower of Hanoi rules |
| **Color-matched drawers** | `sort_color_drawers` | [`sort_color_drawers.md`](../harness/skills/franka/sort_color_drawers.md) | Open colored drawers in a two-tier cabinet, sort matching tabletop items inside, and close each drawer |
| **Tube sorting** | `classify_by_color_tube` | [`classify_by_color_tube.md`](../harness/skills/franka/classify_by_color_tube.md) | Classify tubes by cap color and place each into the matching open-top box |
| **Tile equation** | `solve_equation` | [`solve_equation.md`](../harness/skills/franka/solve_equation.md) | Read a visible equation with a blank slot, pick the matching candidate tile, and place it into the slot |
| **Marker in a cup** | `insert_pen` | [`insert_pen.md`](../harness/skills/franka/insert_pen.md) | Grasp a lying pen/marker, flip it upright, align visually with the wrist camera, and insert it into a cup |
| **Tree handover** | `christmas_tree_upright` | [`christmas_tree_upright.md`](../harness/skills/franka/christmas_tree_upright.md) | Pick up a lying miniature Christmas tree, flip it upright, and place it onto a human's outstretched palm |

---

## Hardware & Configuration

### 1. Hardware Stack

- **Manipulator**: Franka Research 3 (FR3) with Robotiq 2F-85 gripper, exposed through a DROID/Polymetal RPC controller (`control_rpc`).
- **Cameras**: Two calibrated ZED RGB-D cameras — one **external over-shoulder** camera (`T_base_camera`) and one **wrist-mounted** camera (`T_flange_camera`).
- **Local Services**:
  - **SAM3 3D perception service** (`harness/scripts/sam3_service.sh`) on port `18300`.
  - **Local model server**: standard vLLM (`serving/serve_vllm.sh`) or optional `<1 s` DFlash2 speculative decoding (`serving/serve_dflash.py`) on port `18080`, fronted by `serving/local_gateway.py` on port `48710`.

### 2. Configure Your Calibrated Rig

Copy the template configs and fill in your calibrated camera intrinsics (`K`), extrinsics (`T_base_camera`, `T_flange_camera`), table height guard (`table_z_m`), and controller endpoints:

```bash
cp harness/config/fr3.example.json harness/config/fr3.local.json
cp harness/config/franka.settings.example.json harness/config/franka.settings.local.json
```

See [`harness/config/fr3.example.json`](../harness/config/fr3.example.json) and [`harness/config/franka.settings.example.json`](../harness/config/franka.settings.example.json) for all fields.

### 3. Start Local Perception & Model Serving

```bash
# 1) Download Fast-RUA-27B-Real (or use modelscope download)
huggingface-cli download Haodong082399/Fast-RUA-27B-Real --local-dir ./checkpoints/Fast-RUA-27B-Real

# 2) Start SAM3 3D perception service
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt bash harness/scripts/sam3_service.sh start 0 18300

# 3) Start local model server (standard vLLM shown; see serving/README.md for optional <1s DFlash2)
MODEL_PATH=./checkpoints/Fast-RUA-27B-Real \
SERVED_NAME=fast-rua-qwen27b \
CUDA_VISIBLE_DEVICES=0,1 PORT=18080 \
  bash serving/serve_vllm.sh

# 4) Start local capture gateway
python3 serving/local_gateway.py \
  --port 48710 --model fast-rua-qwen27b \
  --upstream http://127.0.0.1:18080/v1/chat/completions
```

### 4. Read-Only Safety Check & Live Execution

Always verify camera streaming, calibration transforms, and RPC connectivity in read-only mode (no robot motion) before enabling motion:

```bash
# Read-only check (no robot motion)
PYTHONPATH=harness/src python3 -m rua_harness.real.franka \
  --robolab --robot-config harness/config/fr3.local.json --check

# Live real-robot execution (press 'q' or Ctrl+C at any time for a safe stop)
OPENAI_API_KEY=dummy PYTHONPATH=harness/src python3 -m rua_harness.real.franka \
  --robolab --allow-motion --manual-stop \
  --robot-config harness/config/fr3.local.json \
  --config harness/config/franka.settings.local.json \
  --task-skill write_whiteboard_math \
  --task "Solve the equation on the whiteboard and write the answer."
```

Additional diagnostic utilities live under `harness/scripts/`:
- [`franka_readonly.py`](../harness/scripts/franka_readonly.py) — non-actuating hardware and camera verification
- [`franka_robolab_check.py`](../harness/scripts/franka_robolab_check.py) — RoboLab-aligned coordinate & observation sanity check
- [`franka_tcp_check.py`](../harness/scripts/franka_tcp_check.py) — end-effector TCP offset verification
- [`franka_sim2real_check.py`](../harness/scripts/franka_sim2real_check.py) — camera orientation and sim-to-real alignment inspection
