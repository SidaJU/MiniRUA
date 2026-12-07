"""Deterministic RGB checkerboard checks. No LLM, SAM, depth, or robot writes.

All transforms map column vectors from the right-hand frame to the left-hand
frame. Translation is in metres. Live capture is deliberately separate from
offline geometry, so recorded evidence can be replayed without hardware.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def write_json(path, data):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    Path(path).write_text(json.dumps(data, indent=2, default=convert, allow_nan=False) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text())


def rigid(value):
    t = np.asarray(value, float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)):
        raise ValueError('Invalid rigid transform')
    return t


def camera_models(config):
    models = {('head' if c['role'] == 'external' else c['role']): c for c in config['cameras']}
    if set(models) != {'head', 'wrist'} or len(config['cameras']) != 2:
        raise ValueError('Expected exactly one external and one wrist camera')
    for name, c in models.items():
        if c['view'] != 'LEFT rectified' or c['translation_units'] != 'meters':
            raise ValueError('Only LEFT rectified images and metre transforms are supported')
        if c['transform_name'] != ('T_base_camera' if name == 'head' else 'T_flange_camera'):
            raise ValueError('Unexpected camera transform convention')
        rigid(c['transform'])
        k = np.asarray(c['K'], float)
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError('Invalid camera intrinsics')
    return models


def board_points(pattern, square_mm):
    if min(pattern) < 3 or not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError('Invalid checkerboard dimensions')
    obj = np.zeros((int(np.prod(pattern)), 3), np.float64)
    obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm / 1000
    return obj


def apply(t, points):
    return points @ t[:3, :3].T + t[:3, 3]


def pose_difference(a, b):
    return {'translation_mm': float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000),
            'rotation_deg': float(np.degrees(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()))}


def mean_pose(poses):
    t = np.eye(4)
    poses = np.asarray(poses)
    t[:3, :3] = Rotation.from_matrix(poses[:, :3, :3]).mean().as_matrix()
    t[:3, 3] = poses[:, :3, 3].mean(axis=0)
    return t


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def project(t_camera_board, obj, k):
    p = apply(t_camera_board, obj)
    if np.any(p[:, 2] <= 0):
        raise ValueError('Checkerboard projects behind the camera')
    q = p @ k.T
    return q[:, :2] / q[:, 2:]


def fit_pose(obj, uv, k):
    uv = np.ascontiguousarray(uv, np.float64).reshape(-1, 2)
    ok, r, t = cv2.solvePnP(obj, uv, k, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError('Checkerboard PnP failed')
    r, t = cv2.solvePnPRefineLM(obj, uv, k, None, r, t)
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(r)[0]
    result[:3, 3] = t.ravel()
    pred = project(result, obj, k)
    return result, rms(np.linalg.norm(pred - uv, axis=1))


def detect(image, pattern):
    if image is None:
        raise ValueError('Cannot read RGB image')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCornersSB(gray, tuple(pattern), flags=(
        cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY))
    if not ok:
        # Most frames take the fast path; retry difficult scale/tilt only once.
        ok, corners = cv2.findChessboardCornersSB(gray, tuple(pattern), flags=(
            cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY))
    if not ok:
        raise ValueError(f'Full {pattern[0]}x{pattern[1]} inner-corner board not detected')
    return corners.reshape(-1, 2).astype(np.float64)


def compare_pair(wrist_uv, head_uv, kw, kh, base_wrist, base_head, pattern, square_mm,
                 order='auto'):
    """Frozen extrinsics are evaluated; per-image PnP is not extrinsic validation."""
    obj = board_points(pattern, square_mm)
    wb, we = fit_pose(obj, wrist_uv, kw)
    bb = base_wrist @ wb
    grid = np.asarray(head_uv).reshape(pattern[1], pattern[0], 2)
    orders = {'same': grid, 'reverse-rows': grid[::-1], 'reverse-cols': grid[:, ::-1],
              'reverse-both': grid[::-1, ::-1]}
    options = []
    for name, points in orders.items():
        if order != 'auto' and name != order:
            continue
        uv = np.ascontiguousarray(points.reshape(-1, 2))
        hb, he = fit_pose(obj, uv, kh)
        candidate = bb @ np.linalg.inv(hb)
        delta = pose_difference(candidate, base_head)
        score = delta['translation_mm'] + 2 * delta['rotation_deg']
        options.append((score, name, uv, hb, he, candidate, delta))
    options.sort(key=lambda x: x[0])
    _, name, uv, hb, he, candidate, delta = options[0]
    # Checkerboards are symmetric. The old pose can disambiguate small drift,
    # but must never silently reinterpret a large relocation as a good match.
    if order == 'auto' and (options[1][0] - options[0][0] < 25
                           or delta['translation_mm'] > 100 or delta['rotation_deg'] > 20):
        raise ValueError('Ambiguous board ordering or large camera relocation; inspect corner labels '
                         'and set --head-order explicitly, or recalibrate')
    predicted = project(np.linalg.inv(base_head) @ bb, obj, kh)
    corners_error = np.linalg.norm(apply(base_head @ hb, obj) - apply(bb, obj), axis=1) * 1000
    center = obj.mean(axis=0, keepdims=True)
    result = {'wrist_pnp_rms_px': we, 'head_pnp_rms_px': he,
              'head_order': name, 'head_order_selected_using_previous_extrinsics': order == 'auto',
              'fixed_extrinsics_cross_reprojection_rms_px': rms(np.linalg.norm(predicted - uv, axis=1)),
              'board_corner_rms_mm': rms(corners_error),
              'board_center_difference_mm': float(np.linalg.norm(apply(base_head @ hb, center) - apply(bb, center)) * 1000),
              'board_rotation_difference_deg': pose_difference(base_head @ hb, bb)['rotation_deg'],
              'candidate_delta_from_saved': delta, 'candidate_T_base_head': candidate.tolist(),
              'wrist_observed_uv_px': np.asarray(wrist_uv).tolist(), 'head_ordered_uv_px': uv.tolist(),
              'head_predicted_uv_px_using_saved_extrinsics': predicted.tolist(),
              'T_base_board_from_wrist': bb.tolist(), 'T_base_board_from_head': (base_head @ hb).tolist()}
    return result, uv, predicted


def overlay(path, image, points, prediction=None):
    vis = image.copy()
    for i, p in enumerate(points):
        xy = tuple(np.rint(p).astype(int))
        cv2.circle(vis, xy, 3, (0, 255, 0), 1)
        if i in (0, len(points) - 1):
            cv2.putText(vis, str(i), xy, cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
    if prediction is not None:
        for p in prediction:
            cv2.drawMarker(vis, tuple(np.rint(p).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 9, 1)
    if not cv2.imwrite(str(path), vis):
        raise OSError(f'Could not save {path}')


@contextmanager
def hardware_lock():
    path = Path.home() / '.local/state/rua_harness/franka.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another Franka session is active; finish it before capturing') from exc
        yield


def capture(args, out, config, *, intrinsic=False):
    # Lazy imports: offline commands do not require ZED or controller packages.
    from .cameras import ZedSource
    from .controller import DroidController
    models = camera_models(config)
    names = ['head', 'wrist'] if not intrinsic or args.camera == 'all' else [args.camera]
    source_config = dict(config, cameras=[models[n] for n in names])
    dataset = {'schema': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
               'kind': 'intrinsics' if intrinsic else 'extrinsics_check', 'config': config,
               'pattern': args.pattern, 'square_mm': args.square_mm, 'frames': [],
               'image_view': 'LEFT rectified', 'depth_used': False,
               'synchronization': 'Sequential images, stationary arm and board required; not hardware synchronized'}
    count = args.views if intrinsic else args.samples
    source = controller = None
    with hardware_lock():
        try:
            if not intrinsic:
                controller = DroidController(config['control_rpc'], allow_motion=False)
                controller.snapshot(idle=True)
            source = ZedSource(source_config, log_dir=out, rgb_only=True)
            last_timestamp = {}
            for i in range(count):
                if intrinsic:
                    input(f'View {i + 1}/{count}: change board position/tilt, hold it still, then press Enter: ')
                before = controller.snapshot(idle=True) if controller else None
                # Capture BOTH images before CPU corner detection or disk writes.
                packets = {name: source.capture(models[name]['serial']) for name in names}
                after = controller.snapshot(idle=True) if controller else None
                row = {'index': i, 'images': {}}
                if controller:
                    delta = pose_difference(before['base_T_flange'], after['base_T_flange'])
                    if delta['translation_mm'] > .5 or delta['rotation_deg'] > .17:
                        raise RuntimeError('Robot moved while capturing the image pair')
                    if not np.allclose(before['F_T_EE'], after['F_T_EE'], atol=1e-7, rtol=0):
                        raise RuntimeError('Tool transform changed during capture')
                    row.update(T_base_flange=after['base_T_flange'], T_base_ee=after['base_T_ee'],
                               F_T_EE=after['F_T_EE'], capture_pose_change=delta)
                for name, packet in packets.items():
                    timestamp = int(packet['timestamp_ns'])
                    if timestamp <= last_timestamp.get(name, 0):
                        raise RuntimeError('Repeated camera frame')
                    last_timestamp[name] = timestamp
                    w, h = models[name]['image_size']
                    if packet['rgb'].shape != (h, w, 3) or str(packet['depth_mode']) != 'NONE':
                        raise ValueError('Unexpected RGB shape or depth was not disabled')
                    file = f'{i:03d}_{name}.png'
                    if not cv2.imwrite(str(out / file), cv2.cvtColor(packet['rgb'], cv2.COLOR_RGB2BGR)):
                        raise OSError('Image save failed')
                    row['images'][name] = {'file': file, 'K_live': packet['K'], 'timestamp_ns': timestamp}
                dataset['frames'].append(row)
                write_json(out / 'capture.json', dataset)
                print(f'Captured {i + 1}/{count}', flush=True)
        finally:
            if source is not None:
                source.close()
            if controller is not None:
                write_json(out / 'controller-audit.json', {'write_rpc_calls': controller.write_calls,
                           'read_only': True, 'close_sends_robot_commands': False})
                controller.close()
    return dataset


def check_dataset(dataset, directory, out, args):
    models = camera_models(dataset['config'])
    pattern, square = dataset['pattern'], dataset['square_mm']
    obj = board_points(pattern, square)
    report = {'schema': 1, 'kind': 'extrinsics_check', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'capture_source': str(directory.resolve()), 'pattern': pattern, 'square_mm': square,
              'reference_cameras': models, 'frames': [], 'errors': [],
              'method': 'Fixed old head extrinsic vs unchanged wrist hand-eye + measured flange pose',
              'limitations': ['Consistency relative to the wrist reference, not absolute base-frame metrology.',
                  'One stationary board pose is a quick check; repeated frames are not independent viewpoints.',
                  'Requires a rigid flat board with correct square size, unchanged wrist mount, and a stationary board.',
                  'Per-camera PnP residual alone does not validate extrinsics or uniquely identify intrinsics.',
                  'Default thresholds are configurable screening values, not a certified task accuracy.'],
              'thresholds': {'board_rms_mm': args.max_mm, 'rotation_deg': args.max_deg,
                             'cross_reprojection_px': args.max_cross_px, 'pnp_rms_px': args.max_pnp_px,
                             'baseline_translation_mm': args.max_drift_mm, 'baseline_rotation_deg': args.max_drift_deg}}
    for frame in dataset['frames']:
        index = frame['index']
        try:
            uv, images, ks = {}, {}, {}
            for name in ('head', 'wrist'):
                record, model = frame['images'][name], models[name]
                image = cv2.imread(str(directory / record['file']))
                if image is None or list(image.shape[1::-1]) != model['image_size']:
                    raise ValueError(f'{name}: image size differs from calibration')
                images[name] = image
                uv[name] = detect(image, pattern)
                # Preserve diagnostic labels even if matching or K checks fail.
                overlay(out / f'{index:03d}_{name}_corners.jpg', image, uv[name])
                ks[name] = np.asarray(model['K'], float)
                if not np.allclose(record['K_live'], ks[name], atol=.05, rtol=0):
                    raise ValueError(f'{name}: live SDK K differs from saved K; check camera mode/intrinsics')
            bw = rigid(frame['T_base_flange']) @ rigid(models['wrist']['transform'])
            bh = rigid(models['head']['transform'])
            result, ordered, projected = compare_pair(uv['wrist'], uv['head'], ks['wrist'], ks['head'],
                                                       bw, bh, pattern, square, args.head_order)
            result['index'] = index
            result['wrist_board_normal_camera'] = fit_pose(obj, uv['wrist'], ks['wrist'])[0][:3, 2].tolist()
            report['frames'].append(result)
            overlay(out / f'{index:03d}_head_check.jpg', images['head'], ordered, projected)
        except (ValueError, KeyError, cv2.error) as exc:
            report['errors'].append({'index': index, 'error': str(exc)})
    frames = report['frames']
    if not frames:
        report['status'] = 'INCONCLUSIVE'
        return report
    candidate = mean_pose([f['candidate_T_base_head'] for f in frames])
    metrics = ('wrist_pnp_rms_px', 'head_pnp_rms_px', 'fixed_extrinsics_cross_reprojection_rms_px',
               'board_corner_rms_mm', 'board_center_difference_mm', 'board_rotation_difference_deg')
    report['summary'] = {key: {'mean': float(np.mean([f[key] for f in frames])),
                              'max': max(f[key] for f in frames)} for key in metrics}
    report['candidate_T_base_head_mean'] = candidate.tolist()
    report['candidate_delta_from_saved'] = pose_difference(candidate, rigid(models['head']['transform']))
    report['candidate_deployed'] = False
    within = (report['summary']['board_corner_rms_mm']['max'] <= args.max_mm
              and report['summary']['board_rotation_difference_deg']['max'] <= args.max_deg
              and report['summary']['fixed_extrinsics_cross_reprojection_rms_px']['max'] <= args.max_cross_px
              and max(report['summary'][f'{n}_pnp_rms_px']['max'] for n in ('head', 'wrist')) <= args.max_pnp_px)
    if args.baseline:
        baseline = read_json(args.baseline)
        if (baseline.get('status') != 'PASS' or baseline.get('kind') != 'extrinsics_check'
                or baseline.get('pattern') != pattern or baseline.get('square_mm') != square
                or baseline.get('reference_cameras') != models):
            report['errors'].append({'error': 'Baseline must be a PASS report with identical calibration and board dimensions'})
        else:
            drift = pose_difference(candidate, rigid(baseline['candidate_T_base_head_mean']))
            report['baseline_comparison'] = {'source': str(args.baseline), **drift,
                'note': 'Board may move between sessions; differing board views can expose systematic PnP/hand-eye errors.'}
            within = within and drift['translation_mm'] <= args.max_drift_mm and drift['rotation_deg'] <= args.max_drift_deg
    report['status'] = 'INCONCLUSIVE' if report['errors'] or len(frames) < 3 else ('PASS' if within else 'REVIEW')
    return report


def save_report(out, report):
    write_json(out / 'report.json', report)
    lines = [f"Status: {report['status']}", f"Kind: {report['kind']}"]
    if 'summary' in report:
        lines += [f'{k}: mean={v["mean"]:.4f}, max={v["max"]:.4f}' for k, v in report['summary'].items()]
    if 'baseline_comparison' in report:
        d = report['baseline_comparison']
        lines.append(f"Change from baseline: {d['translation_mm']:.3f} mm, {d['rotation_deg']:.3f} deg")
    if 'candidate_delta_from_saved' in report:
        d = report['candidate_delta_from_saved']
        lines.append(f"Candidate camera pose vs saved: {d['translation_mm']:.3f} mm, {d['rotation_deg']:.3f} deg")
    for name, result in report.get('cameras', {}).items():
        lines.append(f'{name}: {result.get("status", "INCONCLUSIVE")}')
        if 'reason' in result:
            lines.append(f'  {result["reason"]}')
        if 'sdk_heldout_rms_px' in result:
            lines.append(f"  SDK held-out RMS={result['sdk_heldout_rms_px']:.4f} px; K-refit={result['refit_heldout_rms_px']:.4f} px")
    lines += [str(error) for error in report.get('errors', [])]
    lines += ['No configuration updated. No robot motion commanded.', f'Report: {(out / "report.json").resolve()}']
    (out / 'report.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


def refit_k(points, obj, k, size):
    # These are SDK RECTIFIED images. Keep distortion zero; never apply raw D.
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST
             | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
             | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6)
    result = cv2.calibrateCamera([obj.astype(np.float32)] * len(points),
                                [p.astype(np.float32) for p in points], tuple(size), k.copy(),
                                np.zeros(5), flags=flags)
    if not np.isfinite(result[1]).all() or min(result[1][0, 0], result[1][1, 1]) <= 0:
        raise ValueError('Intrinsic fit returned an invalid K')
    return result[1], float(result[0])


def intrinsic_fit(dataset, directory, out, args):
    models = camera_models(dataset['config'])
    obj = board_points(dataset['pattern'], dataset['square_mm'])
    report = {'schema': 1, 'kind': 'intrinsics_refit', 'status': 'INCONCLUSIVE', 'cameras': {},
              'capture_source': str(directory.resolve()), 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'method': '4-fold whole-view cross-validation of fx,fy,cx,cy; rectified D fixed at zero',
              'candidate_deployed': False, 'limitations': [
                  'Refits the effective rectified K only; not a raw-lens/stereo calibration.',
                  'Requires independent tilted views with broad image coverage; near-duplicate views are rejected.',
                  'Do not copy the candidate K into the current RGB-D adapter: it enforces SDK K and depth alignment.',
                  'Deploying a different image model requires consistent RGB/depth projection and renewed extrinsic validation.']}
    names = ['head', 'wrist'] if args.camera == 'all' else [args.camera]
    for name in names:
        result = report['cameras'][name] = {'status': 'INCONCLUSIVE', 'rejected': []}
        k = np.asarray(models[name]['K'], float)
        size = models[name]['image_size']
        points, normals, indices = [], [], []
        for frame in dataset['frames']:
            try:
                record = frame['images'][name]
                image = cv2.imread(str(directory / record['file']))
                if image is None or list(image.shape[1::-1]) != size:
                    raise ValueError('Image size mismatch')
                if not np.allclose(k, record['K_live'], atol=.05, rtol=0):
                    raise ValueError('Live SDK K changed; do not mix image models in one calibration')
                uv = detect(image, dataset['pattern'])
                pose, _ = fit_pose(obj, uv, k)
                normal = pose[:3, 2]
                if normal[2] < 0:
                    normal = -normal
                grid = uv.reshape(dataset['pattern'][1], dataset['pattern'][0], 2)
                variants = [grid, grid[::-1], grid[:, ::-1], grid[::-1, ::-1]]
                if any(min(rms(np.linalg.norm(v.reshape(-1, 2) - p, axis=1)) for v in variants) < 5 for p in points):
                    raise ValueError('Near-duplicate view (<5 px corner displacement)')
                points.append(uv)
                normals.append(normal)
                indices.append(frame['index'])
                overlay(out / f'{frame["index"]:03d}_{name}_corners.jpg', image, uv)
            except (ValueError, KeyError, cv2.error) as exc:
                result['rejected'].append({'index': frame['index'], 'error': str(exc)})
        result['accepted_view_indices'] = indices
        if len(points) < 12:
            result['reason'] = 'Need at least 12 distinct detected views; collect 16-20 with varied tilt/position'
            continue
        tilt = float(np.degrees(np.arccos(np.clip(np.asarray(normals) @ np.asarray(normals).T, -1, 1))).max())
        coverage = float(cv2.contourArea(cv2.convexHull(np.concatenate(points).astype(np.float32))) / np.prod(size))
        result.update(normal_spread_deg=tilt, image_coverage_fraction=coverage)
        if tilt < 15 or coverage < .15:
            result['reason'] = 'Insufficient pose diversity: require >=15 deg normal spread and >=15% image coverage'
            continue
        try:
            candidate, training = refit_k(points, obj, k, size)
            sdk_errors, fitted_errors, folds = [], [], []
            for fold in range(4):
                train = [p for i, p in enumerate(points) if i % 4 != fold]
                fk, _ = refit_k(train, obj, k, size)
                heldout = []
                for i, p in enumerate(points):
                    if i % 4 == fold:
                        old = fit_pose(obj, p, k)[1]
                        new = fit_pose(obj, p, fk)[1]
                        sdk_errors.append(old)
                        fitted_errors.append(new)
                        heldout.append({'index': indices[i], 'sdk_rms_px': old, 'refit_rms_px': new})
                folds.append({'fold': fold, 'K': fk.tolist(), 'heldout_views': heldout})
            result.update(status='CANDIDATE_ONLY', sdk_K=k.tolist(), candidate_K=candidate.tolist(),
                          rectified_D=[0] * 5, training_rms_px=training, cross_validation=folds,
                          sdk_heldout_rms_px=rms(sdk_errors), refit_heldout_rms_px=rms(fitted_errors),
                          K_delta_px=(candidate - k).tolist(), improves_heldout=rms(fitted_errors) < rms(sdk_errors))
            np.savetxt(out / f'{name}_candidate_K.txt', candidate, fmt='%.12f')
        except (ValueError, cv2.error) as exc:
            result['reason'] = str(exc)
    if all(r['status'] == 'CANDIDATE_ONLY' for r in report['cameras'].values()):
        report['status'] = 'CANDIDATE_ONLY'
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'analyze', 'capture-intrinsics', 'fit-intrinsics'])
    parser.add_argument('--robot-config', type=Path, default=Path('config/fr3.local.json'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--input', type=Path, help='Directory containing capture.json, for offline commands')
    parser.add_argument('--baseline', type=Path, help='Previous PASS report.json, with the same calibration')
    parser.add_argument('--pattern', nargs=2, type=int, default=[8, 5], metavar=('COLS', 'ROWS'))
    parser.add_argument('--square-mm', type=float, default=20)
    parser.add_argument('--samples', type=int, default=5)
    parser.add_argument('--views', type=int, default=16)
    parser.add_argument('--camera', choices=['head', 'wrist', 'all'], default='all')
    parser.add_argument('--head-order', choices=['auto', 'same', 'reverse-rows', 'reverse-cols', 'reverse-both'], default='auto')
    parser.add_argument('--max-mm', type=float, default=5)
    parser.add_argument('--max-deg', type=float, default=1)
    parser.add_argument('--max-cross-px', type=float, default=2)
    parser.add_argument('--max-pnp-px', type=float, default=.5)
    parser.add_argument('--max-drift-mm', type=float, default=3)
    parser.add_argument('--max-drift-deg', type=float, default=.5)
    args = parser.parse_args(argv)
    if args.command in ('analyze', 'fit-intrinsics') and args.input is None:
        parser.error('--input is required for offline commands')
    if args.samples < 3 or args.views < 12:
        parser.error('--samples must be >=3 and --views >=12')
    for key in ('max_mm', 'max_deg', 'max_cross_px', 'max_pnp_px', 'max_drift_mm', 'max_drift_deg'):
        if not np.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error('Thresholds must be finite and positive')
    board_points(args.pattern, args.square_mm)
    cv2.setNumThreads(4)
    out = args.output or Path('results/calibration') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    try:
        if args.command in ('check', 'capture-intrinsics'):
            data = capture(args, out, read_json(args.robot_config), intrinsic=args.command == 'capture-intrinsics')
            directory = out
        else:
            data, directory = read_json(args.input / 'capture.json'), args.input
        acquired_at = time.monotonic()
        if args.command == 'capture-intrinsics':
            print(f'Captured RGB only. Fit with: bash scripts/franka_calibration.sh fit-intrinsics --input {out} --camera {args.camera}')
            return 0
        report = (intrinsic_fit(data, directory, out, args) if args.command == 'fit-intrinsics'
                  else check_dataset(data, directory, out, args))
        report['elapsed_seconds'] = time.monotonic() - start
        report['timing_seconds'] = {'capture_or_load': acquired_at - start,
                                    'analysis': time.monotonic() - acquired_at,
                                    'total': report['elapsed_seconds']}
        save_report(out, report)
        return 0 if report['status'] in ('PASS', 'CANDIDATE_ONLY') else 2
    except (Exception, KeyboardInterrupt) as exc:
        report = {'kind': args.command, 'status': 'INCONCLUSIVE', 'errors': [f'{type(exc).__name__}: {exc}'],
                  'elapsed_seconds': time.monotonic() - start}
        save_report(out, report)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
