"""One launcher per cloud node. Shared RUN storage coordinates startup, failures and shutdown."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAY_QUERY = """
import json, ray, sys
ray.init(address=sys.argv[1], logging_level="ERROR")
print(json.dumps([n["Resources"] for n in ray.nodes() if n["Alive"]]))
ray.shutdown()
"""


@dataclass(frozen=True)
class Plan:
    nodes: int
    rank: int
    trainers: int
    rollouts: int
    gpus: int
    head: str
    port: int
    run: str
    launch_id: str
    slots: int
    mode: str = "separate_async"
    batch: int = 128
    samples_per_group: int = 8
    environment: str = "libero"
    rollout_gpus: int = 8
    simulator_gpus: int = 0
    external_simulator_nodes: int = 0
    external_simulator_gpus: int = 0

    @classmethod
    def from_env(cls, env, job):
        # This cloud contract is the one in vpp2/tools/multi_run_train_nodes.sh:
        # WORLD_SIZE counts nodes, not torchrun's per-GPU processes.
        nodes = int(env.get("NNODES", env.get("WORLD_SIZE", "0")))
        rank = int(env.get("NODE_RANK", env.get("RANK", "-1")))
        if nodes < 2 or not 0 <= rank < nodes:
            raise ValueError("Set NNODES/WORLD_SIZE >= 2 and NODE_RANK/RANK in [0, node count)")
        if int(env.get("LOCAL_RANK", "0")) != 0 or int(env.get("LOCAL_WORLD_SIZE", "1")) != 1:
            raise ValueError("Run this launcher once per node directly, not under torchrun")
        mode = env.get("FAST_RUA_EXECUTION_MODE", "separate_async")
        environment = env.get("RUA_HARNESS_BENCH", "libero")
        if environment not in ("libero", "libero_robotiq", "robolab"):
            raise ValueError("RUA_HARNESS_BENCH must be libero, libero_robotiq or robolab")
        placement = env.get("ROBOLAB_PLACEMENT", "external")
        if environment == "robolab" and placement not in ("external", "colocated"):
            raise ValueError("ROBOLAB_PLACEMENT must be external or colocated")
        simulator_gpus = int(env.get("ROBOLAB_GPUS_PER_NODE", "2")) if environment == "robolab" and placement == "colocated" else 0
        external_nodes = int(env.get("ROBOLAB_SIM_NNODES", "1")) if environment == "robolab" and placement == "external" else 0
        external_gpus = int(env.get("ROBOLAB_SERVER_N", "4")) if external_nodes else 0
        if environment == "robolab" and (mode != "separate_async" or (placement == "colocated" and simulator_gpus not in (2, 4, 6))):
            raise ValueError("RoboLab requires separate_async and 2, 4, or 6 simulator GPUs per rollout node")
        if environment == "robolab" and placement == "external" and (external_nodes < 1 or external_gpus < external_nodes):
            raise ValueError("External RoboLab requires positive simulator node and GPU counts")
        if mode not in ("separate_async", "serial"):
            raise ValueError("FAST_RUA_EXECUTION_MODE must be separate_async or serial")
        # Preserve ~1:3 update/sampling ratio, using power-of-two HSDP replica counts.
        default_trainers = 1 << (max(1, nodes // 4).bit_length() - 1)
        # Five- and six-node deployments reserve two nodes for updates.
        if nodes in (5, 6):
            default_trainers = 2
        if mode == "serial":
            # All GPUs belong to one training pool; its colocated replicas reuse that pool.
            trainers, rollouts = nodes, 0
        else:
            trainers = int(env.get("TRAINER_NNODES", default_trainers))
            rollouts = int(env.get("ROLLOUT_NNODES", nodes - trainers))
            if trainers < 1 or rollouts < 1 or trainers + rollouts != nodes:
                raise ValueError("TRAINER_NNODES + ROLLOUT_NNODES must equal node count, both positive")
            if trainers & (trainers - 1):
                raise ValueError("Use a power-of-two trainer node count for this Fast-RUA recipe")
        samples_per_group = int(env.get("N", "8"))
        if samples_per_group < 1:
            raise ValueError("N must be positive")
        group_multiple = trainers // math.gcd(trainers, samples_per_group)
        default_batch = math.ceil(128 / group_multiple) * group_multiple if mode == "serial" else 128
        batch = int(env.get("BATCH", default_batch))
        if batch < 1 or batch * samples_per_group % trainers:
            raise ValueError("BATCH * N must be positive and divisible by the trainer node count (SP8)")
        gpus = int(env.get("NPROC_PER_NODE", "8"))
        if gpus != 8:
            raise ValueError("This recipe expects 8 B200 GPUs per node")
        head = env.get("MASTER_ADDR", "")
        if not head or head in ("127.0.0.1", "localhost"):
            raise ValueError("MASTER_ADDR must be the head address reachable from every node")
        port = int(env.get("RAY_PORT", env.get("MASTER_PORT", "6379")))
        if not 1 <= port <= 65535 or 3000 <= port <= 5999:
            raise ValueError("RAY_PORT must be valid and outside Ray worker ports 3000..5999")
        launch_id = env.get("LAUNCH_ID", env.get("JOB_ID", "first"))
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", launch_id) or launch_id in (".", ".."):
            raise ValueError("LAUNCH_ID must be a simple filename component")
        run = str(Path(env.get("RUN", str(ROOT / "runs" / job))).resolve())
        slots = int(env.get("LIBERO_SERVERS_PER_NODE", "16"))
        if slots < 1:
            raise ValueError("LIBERO_SERVERS_PER_NODE must be positive")
        sampler_nodes = nodes if mode == "serial" else rollouts
        if int(env.get("RUA_HARNESS_SERVER_N", sampler_nodes * slots)) != sampler_nodes * slots:
            raise ValueError("RUA_HARNESS_SERVER_N must match sampling nodes times slots per node")
        return cls(nodes, rank, trainers, rollouts, gpus, head, port, run, launch_id, slots, mode, batch,
                   samples_per_group, environment, gpus - simulator_gpus, simulator_gpus, external_nodes, external_gpus)

    @property
    def role(self):
        if self.mode == "serial":
            return "hybrid"
        return "trainer" if self.rank < self.trainers else "rollout"

    @property
    def sampler_nodes(self):
        return self.nodes if self.mode == "serial" else self.rollouts

    def shared(self):
        return {k: v for k, v in asdict(self).items() if k != "rank"}

    def assignment(self):
        return {
            **asdict(self),
            "role": self.role,
            "ray_head": self.rank == 0,
            "sampling_nodes": self.sampler_nodes,
            "trajectories_per_update": self.batch * self.samples_per_group,
            "sam3": {
                "gpu": os.environ.get("SAM3_GPU", "7"),
                "url": f"http://127.0.0.1:{os.environ.get('SAM3_PORT', '18300')}",
            }
            if self.role in ("rollout", "hybrid") and not self.external_simulator_nodes
            else None,
        }


def atomic_json(path, value):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def resources_ready(nodes, plan):
    return (
        len(nodes) == plan.nodes + plan.external_simulator_nodes
        and sum(n.get("trainer", 0) for n in nodes) == plan.trainers * plan.gpus
        and sum(n.get("rollout", 0) for n in nodes) == plan.rollouts * plan.rollout_gpus
        and (sum(n.get("libero", 0) for n in nodes) == plan.sampler_nodes * plan.slots
             if plan.environment in ("libero", "libero_robotiq") else
             sum(n.get("robolab", 0) for n in nodes) == plan.rollouts * plan.simulator_gpus + plan.external_simulator_gpus)
        and all(n.get("GPU", 0) == plan.gpus for n in nodes if n.get("trainer", 0) or n.get("rollout", 0))
        and (plan.mode != "serial" or all(
            n.get("trainer", 0) == plan.gpus and n.get("libero", 0) == plan.slots for n in nodes
        ))
    )


class Launcher:
    def __init__(self, plan, overrides):
        self.plan, self.overrides = plan, overrides
        self.control = Path(plan.run) / "cluster" / plan.launch_id
        self.env = dict(os.environ)
        # Scheduler rendezvous variables must not leak into Ray's per-GPU torch workers.
        for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "MASTER_ADDR", "MASTER_PORT"):
            self.env.pop(key, None)
        self.env.update(
            RUN=plan.run,
            GPU="b200",
            TRAINER_NNODES=str(plan.trainers),
            ROLLOUT_NNODES=str(plan.rollouts),
            RUA_HARNESS_SERVER_N=str(plan.sampler_nodes * plan.slots),
            FAST_RUA_EXECUTION_MODE=plan.mode,
            BATCH=str(plan.batch),
            N=str(plan.samples_per_group),
            PORT=str(plan.port),
            RAY_ADDRESS=f"{plan.head}:{plan.port}",
        )
        self.env.setdefault("RUA_HARNESS_ENV", "/dev/null")
        if plan.environment == "libero_robotiq":
            self.env["RUA_HARNESS_LIBERO_ROBOT"] = "mixed"
            self.env["RUA_HARNESS_LIBERO_CAMERA_CONFIG"] = self.env.get("RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_CONFIG") or str(Path(self.env["RUA_HARNESS_ROOT"]) / "config/libero.fr3.cameras.json")
            self.env["RUA_HARNESS_LIBERO_CAMERA_VIEW"] = self.env.get("RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_VIEW", "random")
            self.env["RUA_HARNESS_LIBERO_CAMERA_SEED"] = self.env.get("RUA_HARNESS_LIBERO_ROBOTIQ_SEED", "0")
        elif plan.environment == "libero":
            self.env.update(RUA_HARNESS_LIBERO_ROBOT="panda", RUA_HARNESS_LIBERO_CAMERA_CONFIG="native",
                            RUA_HARNESS_LIBERO_CAMERA_VIEW="native", RUA_HARNESS_LIBERO_CAMERA_SEED="0")
        if plan.environment == "robolab":
            self.env.update(ROBOLAB_SERVER_N=str(plan.rollouts * plan.simulator_gpus + plan.external_simulator_gpus),
                            ROLLOUT_GPUS_PER_NODE=str(plan.rollout_gpus),
                            ROBOLAB_GPUS_PER_NODE=str(plan.simulator_gpus))
        self.python = str(Path(self.env["VERL_ENV"]) / "bin/python")
        self.ray = str(Path(self.env["VERL_ENV"]) / "bin/ray")
        self.ray_process = self.training = None
        self.owns_ray = self.joined = False
        self.sam_pid = (
            Path(self.env["RUA_HARNESS_ROOT"])
            / "logs"
            / f"sam3_{socket.gethostname().split('.')[0]}_{self.env.get('SAM3_PORT', '18300')}.pid"
        )
        self.old_sam_pid = self.sam_pid.read_text() if self.sam_pid.exists() else None
        self.deadline = time.monotonic() + float(self.env.get("CLUSTER_START_TIMEOUT_S", "1800"))
        self.heartbeat_timeout = float(self.env.get("CLUSTER_HEARTBEAT_TIMEOUT_S", "180"))
        self.log = None

    def join(self):
        manifest = {
            "plan": self.plan.shared(),
            "overrides": self.overrides,
            "sam3_port": self.env.get("SAM3_PORT", "18300"),
            "sam3_gpu": self.env.get("SAM3_GPU", "7"),
            "model": self.env["MODEL"],
            "rollout_gpu_memory": self.env.get("ROLLOUT_GPU_MEMORY_UTILIZATION", "0.80"),
            "serial_gpu_memory": self.env.get("SERIAL_GPU_MEMORY_UTILIZATION", "0.75"),
            "libero_robot": self.env.get("RUA_HARNESS_LIBERO_ROBOT", "panda"),
            "libero_camera_config": self.env.get("RUA_HARNESS_LIBERO_CAMERA_CONFIG", "default"),
            "libero_camera_view": self.env.get("RUA_HARNESS_LIBERO_CAMERA_VIEW", "right"),
            "libero_camera_seed": self.env.get("RUA_HARNESS_LIBERO_CAMERA_SEED", "0"),
            "robolab_apps_per_gpu": self.env.get("ROBOLAB_APPS_PER_GPU", "4"),
        }
        if self.plan.rank == 0:
            # Never reuse stale completion files or overwrite a live launch. Resumes use a fresh LAUNCH_ID.
            self.control.mkdir(parents=True, exist_ok=False)
            atomic_json(self.control / "launch.json", manifest)
        else:
            while not (self.control / "launch.json").exists():
                if time.monotonic() > self.deadline:
                    raise TimeoutError("Head manifest missing: check shared RUN mount and rank 0 logs")
                time.sleep(2)
        if json.loads((self.control / "launch.json").read_text()) != manifest:
            raise ValueError("Node settings disagree with the head's launch.json")
        if (self.control / "finished.json").exists():
            raise ValueError("Launch already finished; set a fresh LAUNCH_ID to resume this RUN")
        with (self.control / f"rank-{self.plan.rank}.json").open("x") as f:
            json.dump({**self.plan.assignment(), "hostname": socket.gethostname()}, f)
        self.joined = True
        self.tick()

    def tick(self):
        (self.control / f"heartbeat-{self.plan.rank}").touch()
        failures = sorted(self.control.glob("failed-*.json"))
        if failures:
            raise RuntimeError(f"A node failed: {failures[0].read_text()}")
        if self.ray_process is not None and self.ray_process.poll() is not None:
            raise RuntimeError(f"Local Ray/SAM launcher exited: {self.ray_process.returncode}; see node log")
        for path in self.control.glob("heartbeat-*"):
            if time.time() - path.stat().st_mtime > self.heartbeat_timeout:
                raise TimeoutError(f"Node heartbeat lost: {path.name}")

    def start_node(self):
        required = [self.python, self.ray, self.env["MODEL"]]
        if self.plan.role in ("rollout", "hybrid"):
            required += [
                self.env[k]
                for k in (
                    "RUA_HARNESS_PYTHON",
                    "RUA_HARNESS_LIBERO_PYTHON",
                    "RUA_HARNESS_LIBERO_ENV",
                    "SAM3_PYTHON",
                    "SAM3_CHECKPOINT_PATH",
                )
            ]
            required += [
                str(Path(self.env["WORK_DIR"]) / "envs/mesa/share/glvnd/egl_vendor.d/50_mesa.json"),
                str(Path(self.env["RUA_HARNESS_HOST_LIB"]) / "libgthread-2.0.so.0"),
            ]
        for path in required:
            if not Path(path).exists():
                raise FileNotFoundError(f"Required cloud deployment file is missing: {path}")
        if self.plan.environment == "robolab" and self.plan.role == "rollout" and self.plan.simulator_gpus:
            for key in ("ROBOLAB_PYTHON", "ROBOLAB_OMNI_CONFIG_PATH", "ROBOLAB_HOST_LIB_DIR"):
                if not Path(self.env[key]).exists():
                    raise FileNotFoundError(f"Missing {key}: {self.env[key]}; run prepare_rua_harness_robolab.sh")
        # Do not stop/reconfigure a Ray instance belonging to a different job on this node.
        local_env = {k: v for k, v in self.env.items() if k != "RAY_ADDRESS"}
        existing = subprocess.run(
            [self.ray, "status", "--address=auto"], env=local_env, capture_output=True, timeout=30
        )
        if existing.returncode == 0:
            raise RuntimeError("A Ray instance is already running here; use a clean job container")
        address = f"{self.plan.head}:{self.plan.port}"
        if self.plan.role in ("rollout", "hybrid"):
            self.env["RUA_HARNESS_RAY_ROLE"] = self.plan.role
            command = (["bash", str(ROOT / "scripts/start_ray_node.sh"), "rollout"]
                       if self.plan.external_simulator_nodes else
                       ["bash", str(ROOT / "scripts/start_rua_harness_rollout_node.sh")])
            if self.plan.rank:
                command.append(address)
        else:
            command = ["bash", str(ROOT / "scripts/start_ray_node.sh"), "trainer"]
            if self.plan.rank:
                command.append(address)
        self.log = (self.control / f"node-{self.plan.rank}.log").open("a")
        self.ray_process = subprocess.Popen(
            command, env=self.env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
        )
        self.owns_ray = True

    def await_cluster(self):
        while time.monotonic() < self.deadline:
            self.tick()
            try:
                probe = subprocess.run(
                    [self.python, "-c", RAY_QUERY, self.env["RAY_ADDRESS"]],
                    env=self.env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if probe.returncode == 0:
                    nodes = json.loads(probe.stdout.strip().splitlines()[-1])
                    atomic_json(self.control / "resources.json", nodes)
                    if resources_ready(nodes, self.plan):
                        return
            except (subprocess.TimeoutExpired, ValueError, IndexError):
                pass
            time.sleep(3)
        raise TimeoutError("Cluster did not become ready; inspect cluster/<LAUNCH_ID>/node-*.log and resources.json")

    def execute(self):
        self.join()
        print(json.dumps(self.plan.assignment()), flush=True)
        if self.plan.rank:
            while True:
                self.tick()
                if time.monotonic() > self.deadline:
                    raise TimeoutError("Head Ray port did not become reachable")
                try:
                    with socket.create_connection((self.plan.head, self.plan.port), timeout=2):
                        break
                except OSError:
                    time.sleep(2)
        self.start_node()
        if self.plan.rank == 0:
            self.await_cluster()
            print("All nodes and node-local SAM3 services ready; starting Fast-RUA training", flush=True)
            recipe = "run_rua_harness_libero_serial.sh" if self.plan.mode == "serial" else "run_rua_harness_libero.sh"
            if self.plan.environment == "robolab":
                recipe = "run_rua_harness_robolab.sh"
            self.training = subprocess.Popen(
                ["bash", str(ROOT / "examples/models/qwen3_8_27b/train" / recipe), *self.overrides],
                env=self.env,
                start_new_session=True,
            )
            while self.training.poll() is None:
                self.tick()
                time.sleep(3)
            code = self.training.returncode
            atomic_json(self.control / "finished.json", {"exit_code": code})
            return code
        while True:
            # Check completion before local Ray liveness: head may already be shutting down.
            finished = self.control / "finished.json"
            if finished.exists():
                return int(json.loads(finished.read_text())["exit_code"])
            self.tick()
            time.sleep(3)

    @staticmethod
    def terminate(process):
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            except ProcessLookupError:
                pass

    def close(self):
        self.terminate(self.training)
        # Give peers time to see completion before the head's Ray disappears.
        if self.plan.rank == 0 and self.joined and (self.control / "finished.json").exists():
            deadline = time.monotonic() + 45
            while len(list(self.control.glob("stopped-*.json"))) < self.plan.nodes - 1 and time.monotonic() < deadline:
                time.sleep(1)
        self.terminate(self.ray_process)
        if self.owns_ray:
            subprocess.run(
                [self.ray, "stop", "--force"], env=self.env, stdout=self.log, stderr=subprocess.STDOUT, timeout=45
            )
            if self.plan.role in ("rollout", "hybrid") and self.sam_pid.exists() and self.sam_pid.read_text() != self.old_sam_pid:
                subprocess.run(
                    [
                        "bash",
                        str(Path(self.env["RUA_HARNESS_ROOT"]) / "scripts/sam3_service.sh"),
                        "stop",
                        self.env.get("SAM3_PORT", "18300"),
                    ],
                    env=self.env,
                    stdout=self.log,
                    stderr=subprocess.STDOUT,
                    timeout=45,
                )
        if self.joined:
            atomic_json(self.control / f"stopped-{self.plan.rank}.json", {"time": time.time()})
        if self.log:
            self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_job = "002_qwen_rua_harness_libero_serial" if os.environ.get("FAST_RUA_EXECUTION_MODE") == "serial" else "001_qwen_rua_harness_libero"
    parser.add_argument("job_name", nargs="?", default=default_job)
    parser.add_argument("--dry-run", action="store_true", default=os.environ.get("DRY_RUN") == "1")
    args, overrides = parser.parse_known_args()
    plan = Plan.from_env(os.environ, args.job_name)
    if args.dry_run:
        print(json.dumps(plan.assignment(), indent=2))
        return 0
    launcher = Launcher(plan, overrides)

    def interrupted(signum, frame):
        raise RuntimeError(f"Launcher interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        return launcher.execute()
    except Exception as exc:
        traceback.print_exc()
        if launcher.joined:
            atomic_json(launcher.control / f"failed-{plan.rank}.json", {"error": str(exc), "rank": plan.rank})
            if plan.rank == 0:
                atomic_json(launcher.control / "finished.json", {"exit_code": 1, "error": str(exc)})
        return 1
    finally:
        launcher.close()


if __name__ == "__main__":
    raise SystemExit(main())
