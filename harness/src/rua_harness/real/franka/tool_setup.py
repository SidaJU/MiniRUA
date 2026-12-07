"""Explicit operator setup for Franka's official EE=TCP frame; never moves the arm."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

import numpy as np
from .tcp import nominal_flange_tcp


def setup(rpc, *, apply=False):
    status = rpc.get_service_status()
    job = rpc.get_action_chunk_status()
    if status.get('controlling') or job.get('status') == 'running':
        raise RuntimeError('A controller/job is active; tool setup will not stop or take it over')
    report = rpc.configure_official_tcp(bool(apply))
    if report.get('motion_executed') is not False:
        raise RuntimeError('Unexpected tool setup response')
    # Restore only read-only state access. This never arms FCI or recovers faults.
    rpc.launch_robot()
    packet = rpc.get_observation_state()['robot']
    if not packet.get('available') or packet.get('error'):
        raise RuntimeError('Fresh tool feedback unavailable after setup')
    actual = np.asarray(packet['tool_configuration']['F_T_EE']).reshape(4, 4, order='F')
    configured = np.allclose(actual, nominal_flange_tcp(), atol=1e-7, rtol=0)
    if configured != report.get('configured') or (apply and not configured):
        raise RuntimeError('Official TCP feedback does not match the requested configuration')
    return dict(report, read_only_state_connected=True, F_T_EE_verified=actual.tolist())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--robot-config', type=Path, default=Path('config/fr3.local.json'))
    ap.add_argument('--apply', action='store_true', help='Set the nominal 150 mm TCP via Robot::setEE; no motion')
    args = ap.parse_args(argv)
    cfg = json.loads(args.robot_config.read_text())
    lock_path = Path.home()/'.local/state/rua_harness/franka.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import zerorpc
        rpc = zerorpc.Client(timeout=15)
        rpc.connect(cfg['control_rpc'])
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        out = Path('results/tool_setup')/f'official_tcp_{stamp}.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        record = dict(apply=args.apply, timestamp_utc=stamp)
        try:
            record.update(setup(rpc, apply=args.apply))
        except Exception as exc:
            record['error'] = str(exc)
            raise
        finally:
            out.write_text(json.dumps(record, indent=2)+'\n')
            rpc.close()
            print('Tool setup record:', out.resolve())
        print('Official TCP configured; no arm/gripper motion.' if record['configured'] else
              'Official TCP not configured. Use --apply after enabling FCI with the arm stationary.')
        return 0 if record['configured'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
