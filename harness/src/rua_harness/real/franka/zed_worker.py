"""Camera-only helper run by the workstation's existing ZED Python, not policy Python."""
import argparse
import io
import json
import grp
import os
from pathlib import Path
import pwd
import shlex
import shutil
import signal
import subprocess
import sys
import time
from multiprocessing.connection import Connection


class DualVideoRecorder:
    """Streams 640x360 H.264 MP4s for over_shoulder, wrist, and side-by-side combined."""

    def __init__(self, out_dir, role_by_serial, fps=15, wrist_rotate_180=False):
        self.out_dir = Path(out_dir)
        self.wrist_rotate_180 = bool(wrist_rotate_180)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.role_by_serial = dict(role_by_serial)
        self.fps = max(1, min(30, int(fps)))
        self.procs = {}
        self.frames = 0
        self.started_unix_s = time.time()
        self.errors = []
        self.active = False
        ffmpeg = shutil.which('ffmpeg')
        if not ffmpeg:
            self.errors.append('ffmpeg not found on PATH')
            return
        try:
            for name, size in [('over_shoulder', '640x360'), ('wrist', '640x360'), ('combined', '1280x360')]:
                out_path = self.out_dir / f'{name}.mp4'
                cmd = [
                    ffmpeg, '-y', '-loglevel', 'error',
                    '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                    '-s', size, '-r', str(self.fps), '-i', 'pipe:0',
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '23',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(out_path),
                ]
                self.procs[name] = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
                )
            self.active = True
        except Exception as exc:
            self.errors.append(f'init: {type(exc).__name__}: {exc}')
            self.close()

    def write_pair(self, bgr_by_role):
        if not self.active:
            return
        os_img = bgr_by_role.get('over_shoulder')
        wr_img = bgr_by_role.get('wrist')
        if os_img is None or wr_img is None:
            return
        try:
            import numpy as np
            if self.wrist_rotate_180:
                wr_img = np.ascontiguousarray(wr_img[::-1, ::-1])
            comb = np.ascontiguousarray(np.concatenate([os_img, wr_img], axis=1))
            for name, frame in (('over_shoulder', os_img), ('wrist', wr_img), ('combined', comb)):
                proc = self.procs.get(name)
                if proc is not None and proc.stdin is not None and proc.poll() is None:
                    proc.stdin.write(frame.tobytes())
            self.frames += 1
        except Exception as exc:
            self.errors.append(f'write: {type(exc).__name__}: {exc}')
            self.active = False

    def close(self):
        self.active = False
        ended = time.time()
        for name, proc in list(self.procs.items()):
            try:
                if proc.stdin is not None:
                    try:
                        proc.stdin.flush()
                    except OSError:
                        pass
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                    proc.stdin = None
                proc.wait(timeout=8)
                err = proc.stderr.read() if proc.stderr is not None else b"" 
                if proc.returncode not in (0, None) and err:
                    self.errors.append(f'{name}: {err.decode(errors="replace").strip()}')
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            except Exception as exc:
                self.errors.append(f'close {name}: {type(exc).__name__}: {exc}')
        self.procs.clear()
        dur = max(1e-6, ended - self.started_unix_s)
        meta = {
            'started_unix_s': self.started_unix_s,
            'ended_unix_s': ended,
            'duration_s': round(dur, 3),
            'configured_fps': self.fps,
            'wrist_rotate_180': self.wrist_rotate_180,
            'frames_written': self.frames,
            'effective_fps': round(self.frames / dur, 2),
            'files': {
                name: str((self.out_dir / f'{name}.mp4').resolve())
                for name in ('over_shoulder', 'wrist', 'combined')
                if (self.out_dir / f'{name}.mp4').exists()
            },
            'errors': self.errors,
        }
        try:
            (self.out_dir / 'video_meta.json').write_text(json.dumps(meta, indent=2) + '\n')
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fd', type=int, required=True)
    parser.add_argument('--serials', nargs='+', type=int, required=True)
    parser.add_argument('--depth-mode', choices=['PERFORMANCE', 'NEURAL'], default='PERFORMANCE')
    parser.add_argument('--confidence-threshold', type=int, choices=range(101), default=50)
    parser.add_argument('--rgb-only', action='store_true', help='Disable depth for checkerboard calibration')
    parser.add_argument('--record-dir', default='', help='Optional directory to save continuous MP4 videos')
    parser.add_argument('--record-fps', type=int, default=15)
    parser.add_argument('--wrist-rotate-180', action='store_true', help='Rotate recorded wrist video frames by 180 degrees')
    parser.add_argument('--roles', nargs='*', default=[], help='Optional serial:role mappings')
    args = parser.parse_args()
    # Old desktop sessions may predate the user's membership in the existing zed group.
    # Activate only that already-granted membership; no SDK permissions are modified.
    if not os.access('/usr/local/zed/lib/libsl_zed.so', os.R_OK):
        try:
            group = grp.getgrnam('zed')
        except KeyError:
            group = None
        if (group is not None and group.gr_gid not in set(os.getgroups()) | {os.getgid()}
                and pwd.getpwuid(os.getuid()).pw_name in group.gr_mem):
            os.execv('/usr/bin/sg', ['sg', 'zed', '-c', shlex.join([sys.executable, *sys.argv])])

    # Ignore SIGINT in worker so parent clean close() finalizes MP4 headers on Ctrl+C.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    stop_flag = [False]
    def _on_term(_signum, _frame):
        stop_flag[0] = True
    signal.signal(signal.SIGTERM, _on_term)

    role_by_serial = {}
    for item in args.roles:
        if ':' in item:
            s_str, r_str = item.split(':', 1)
            role_by_serial[int(s_str)] = 'over_shoulder' if r_str in ('external', 'head', 'over_shoulder') else 'wrist'

    conn = Connection(args.fd)
    cameras = {}
    recorder = None
    try:
        import numpy as np
        import pyzed.sl as sl
        runtime = sl.RuntimeParameters()
        runtime.confidence_threshold = args.confidence_threshold
        runtime.texture_confidence_threshold = 100
        runtime_rgb = sl.RuntimeParameters()
        runtime_rgb.enable_depth = False

        for serial in args.serials:
            cam = sl.Camera()
            cameras[serial] = cam
            init = sl.InitParameters()
            init.set_from_serial_number(serial)
            init.camera_resolution = sl.RESOLUTION.HD720
            init.camera_fps = 30
            init.coordinate_units = sl.UNIT.METER
            init.depth_mode = sl.DEPTH_MODE.NONE if args.rgb_only else getattr(sl.DEPTH_MODE, args.depth_mode)
            init.depth_minimum_distance = .2
            init.depth_maximum_distance = 4.
            init.depth_stabilization = 0
            init.camera_disable_self_calib = True
            if cam.open(init) != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f'Cannot open ZED {serial}')
            # Match the stationary table measurement's startup warmup.
            for _ in range(25):
                if cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                    raise RuntimeError(f'ZED warmup failed: {serial}')

        if args.record_dir and not args.rgb_only and len(role_by_serial) == 2:
            recorder = DualVideoRecorder(args.record_dir, role_by_serial, fps=args.record_fps, wrist_rotate_180=args.wrist_rotate_180)

        period = 1.0 / max(1, args.record_fps)
        next_tick = time.monotonic()
        rec_mats = {s: sl.Mat() for s in cameras}

        def record_once():
            if recorder is None or not recorder.active:
                return
            pair = {}
            for s, cam in cameras.items():
                role = role_by_serial.get(s)
                if role is None:
                    continue
                if cam.grab(runtime_rgb) == sl.ERROR_CODE.SUCCESS and cam.retrieve_image(rec_mats[s], sl.VIEW.LEFT) == sl.ERROR_CODE.SUCCESS:
                    arr = rec_mats[s].get_data()
                    pair[role] = np.ascontiguousarray(arr[::2, ::2, :3])
            if len(pair) == 2:
                recorder.write_pair(pair)

        while not stop_flag[0]:
            if recorder is not None and recorder.active:
                now = time.monotonic()
                if now >= next_tick:
                    record_once()
                    next_tick = max(now + 0.005, next_tick + period)
                wait_s = max(0.0, min(0.05, next_tick - time.monotonic()))
                if not conn.poll(wait_s):
                    continue
            else:
                if not conn.poll(0.2):
                    continue
            request = json.loads(conn.recv_bytes(1024))
            if request.get('close'):
                break
            cam = cameras[request['serial']]
            rgb, depth = sl.Mat(), sl.Mat()
            try:
                # Discard one pending frame before returning a current stationary observation.
                for _ in range(2):
                    if cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                        raise RuntimeError('ZED grab failed')
                if cam.retrieve_image(rgb, sl.VIEW.LEFT) != sl.ERROR_CODE.SUCCESS:
                    raise RuntimeError('ZED RGB retrieval failed')
                if not args.rgb_only and cam.retrieve_measure(depth, sl.MEASURE.DEPTH) != sl.ERROR_CODE.SUCCESS:
                    raise RuntimeError('ZED depth retrieval failed')
                c = cam.get_camera_information().camera_configuration.calibration_parameters.left_cam
                k = np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]])
                buffer = io.BytesIO()
                arrays = {} if args.rgb_only else {'depth': depth.get_data().copy()}
                np.savez(buffer, **arrays, rgb=rgb.get_data()[..., [2, 1, 0]].copy(), K=k,
                         depth_mode=np.asarray('NONE' if args.rgb_only else args.depth_mode),
                         confidence_threshold=np.int64(args.confidence_threshold),
                         timestamp_ns=np.int64(cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()))
                conn.send_bytes(b'N' + buffer.getvalue())
            finally:
                rgb.free()
                depth.free()
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            conn.send_bytes(b'E' + f'{type(exc).__name__}: {exc}'.encode())
        except (OSError, EOFError):
            pass
        raise
    finally:
        if recorder is not None:
            recorder.close()
        for cam in cameras.values():
            try:
                cam.close()
            except Exception:
                pass
        conn.close()


if __name__ == '__main__':
    main()
