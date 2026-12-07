"""RoboLab Kit process implementing RuaHarness's numpy socket protocol."""
import os
from pathlib import Path
import socket
import sys
import time
import traceback


def serve(sock, backend):
    from rua_harness.benches import wire
    from .backend import Refused
    while True:
        try:
            req = wire.recv(sock)
        except wire.WireError:
            return
        op, args = req.get('op'), req.get('args') or {}
        start = time.monotonic()
        try:
            reply = dict(ok=True, **backend.handle(op, args))
        except (Refused, ValueError) as exc:
            # Only explicit argument rejection is recoverable by the agent.
            # Unexpected failures must become infrastructure failures, not 0 SR.
            if not isinstance(exc, Refused):
                reply = dict(ok=False, kind='crash', error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc())
            else:
                reply = dict(ok=False, kind='refused', error=str(exc))
        except Exception as exc:
            reply = dict(ok=False, kind='crash', error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc())
        if reply.get('kind') == 'crash' and reply.get('trace'):
            print(reply['trace'], file=sys.stderr, flush=True)
        reply['status'] = {} if op == 'open' and not reply['ok'] else backend.status()
        reply['seconds'] = time.monotonic() - start
        try:
            wire.send(sock, reply)
        except wire.WireError:
            return
        if op == 'close' or not reply['ok'] and reply.get('kind') == 'crash':
            return


def main():
    if repo_root := os.environ.get('ROBOLAB_FAST_RUA_ROOT'):
        root = Path(repo_root).resolve(strict=True)
        sys.path.insert(0, str(root / 'src' if (root / 'src').is_dir() else root))
    from fast_rua.envs.robolab.kit_runtime import KitRuntime
    fd = int(sys.argv[1])
    output = Path.cwd() / 'native_robolab'
    os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
    os.environ.setdefault('OMNI_KIT_ALLOW_ROOT', '1')
    output.mkdir(parents=True, exist_ok=True)
    for variable, name in {'XDG_CACHE_HOME': 'cache', 'CUDA_CACHE_PATH': 'cuda',
                           '__GL_SHADER_DISK_CACHE_PATH': 'glcache', 'OPTIX_CACHE_PATH': 'optix',
                           'XDG_RUNTIME_DIR': 'runtime'}.items():
        directory = output / name
        directory.mkdir(mode=0o700, exist_ok=True)
        os.environ[variable] = str(directory)
    render_gpu = os.environ.get('ROBOLAB_RENDER_GPU')
    if render_gpu is None or not render_gpu.isdigit():
        raise RuntimeError('ROBOLAB_RENDER_GPU must be the admitted NVML GPU index')
    kit_args = (KitRuntime.KIT_ARGS + f' --portable --portable-root {output / "kit"}'
                + f' --/renderer/multiGpu/enabled=false --/renderer/activeGpu={render_gpu} --/physics/cudaDevice=0')
    # CUDA_VISIBLE_DEVICES is chosen by the caller; each App sees local GPU 0.
    runtime = KitRuntime(['--output-dir', str(output), '--headless', '--enable_cameras',
                          '--device', 'cuda:0', '--kit_args', kit_args])
    with runtime.running():
        from .backend import Backend
        backend = Backend(output)
        with socket.socket(fileno=fd) as sock:
            serve(sock, backend)


if __name__ == '__main__':
    main()
