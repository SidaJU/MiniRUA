"""Serve native RoboLab environments over persistent, mutually authenticated TLS sessions."""
from __future__ import annotations

import argparse
import itertools
import os
import queue
import signal
import socket
import socketserver
import ssl
import subprocess
import sys
import threading
from pathlib import Path

from .. import wire
from ..session import server_env

MODULE = "rua_harness.benches.robolab.server"


class RoboLabHandler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        self.request.settimeout(15)
        try:
            with server.tls.wrap_socket(self.request, server_side=True) as client:
                request = wire.recv(client)
                if request == {"op": "health"}:
                    wire.send(client, {"ok": True, "available_slots": server.slots.qsize()})
                    return
                if request["op"] != "hello" or request["args"]["module"] != MODULE:
                    raise ValueError("expected a RoboLab hello")
                log = Path(request["args"]["log"]).resolve()
                if log.name != "server.log" or not log.is_relative_to(server.record_root):
                    raise ValueError("episode log must be under the shared record root")
                try:
                    slot = server.slots.get_nowait()
                except queue.Empty:
                    wire.send(client, {"ok": False, "error": "all RoboLab simulator slots are busy"})
                    return
                try:
                    self.run_episode(client, log, slot)
                finally:
                    server.slots.put(slot)
        except (KeyError, TypeError, ValueError, OSError, wire.WireError) as exc:
            print(f"RoboLab connection ended: {exc}", flush=True)

    def run_episode(self, client, log, slot):
        server = self.server
        gpu, cpus = slot
        env = server_env(None, None)
        env.update(ROBOLAB_RENDER_GPU=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        upstream, worker_socket = socket.socketpair()
        with upstream, worker_socket:
            with log.open("ab") as output:
                command = ["taskset", "-c", cpus, sys.executable, "-m", MODULE, str(worker_socket.fileno())]
                process = subprocess.Popen(command, cwd=log.parent, env=env, pass_fds=(worker_socket.fileno(),),
                                           stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
            worker_socket.close()
            with server.lock:
                server.workers.add(process)
                episode = next(server.serial)
            try:
                client.settimeout(3700)
                upstream.settimeout(1800)
                wire.send(client, {"ok": True, "pid": process.pid, "episode": episode, "gpu": gpu})
                print(f"RoboLab worker {process.pid} on GPU {gpu} for {log.parent.name}", flush=True)
                while True:
                    request = wire.recv(client)
                    wire.send(upstream, request)
                    reply = wire.recv(upstream)
                    wire.send(client, reply)
                    if request.get("op") == "close" or reply.get("kind") == "crash":
                        break
            finally:
                upstream.close()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                finally:
                    with server.lock:
                        server.workers.discard(process)


class RoboLabDaemon(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, address, tls, record_root, gpus, slots_per_gpu):
        super().__init__(address, RoboLabHandler)
        self.tls = tls
        self.record_root = record_root
        self.slots = queue.Queue()
        self.lock = threading.Lock()
        self.workers = set()
        self.serial = itertools.count(1)
        cpu_ids = sorted(os.sched_getaffinity(0))
        count = len(gpus) * slots_per_gpu
        for index, gpu in enumerate(gpus * slots_per_gpu):
            cpus = cpu_ids[index::count] or [cpu_ids[index % len(cpu_ids)]]
            self.slots.put((gpu, ",".join(map(str, cpus))))

    def stop_workers(self):
        with self.lock:
            for worker in self.workers:
                worker.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--record-root", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--slots-per-gpu", type=int, default=2)
    parser.add_argument("--ca", required=True)
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args()
    if args.slots_per_gpu < 1 or len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU indices must be distinct and slots per GPU must be positive")
    tls = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=args.ca)
    tls.load_cert_chain(args.cert, args.key)
    tls.verify_mode = ssl.CERT_REQUIRED

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with RoboLabDaemon((args.bind, args.port), tls, args.record_root.resolve(strict=True),
                       args.gpus, args.slots_per_gpu) as server:
        print(f"RoboLab simulation service ready on {args.bind}:{args.port} with {server.slots.qsize()} slots",
              flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.stop_workers()


if __name__ == "__main__":
    main()
