"""Reconfigure an owned idle RoboLab daemon. Used only after the previous batch drains."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--bind',required=True);p.add_argument('--tls-dir',required=True);p.add_argument('--slots-per-gpu',type=int,required=True);a=p.parse_args()
 info=ROOT/'results/robolab'/f'service-{a.name}-final-20261202.json'
 if info.exists():
  old=json.loads(info.read_text());proc=Path('/proc')/str(old['pid'])
  if proc.exists() and (proc/'cmdline').read_bytes():
   cmd=(proc/'cmdline').read_bytes();assert b'rua_harness.benches.robolab.daemon' in cmd and str(ROOT/'results/robolab').encode() in cmd
   # Never kill active simulator workers when changing the idle service's capacity.
   for child in Path('/proc').iterdir():
    if not child.name.isdigit():continue
    try:
     status=(child/'status').read_text();ppid=int(next(l for l in status.splitlines() if l.startswith('PPid:')).split()[1])
     assert ppid!=old['pid'] or b'rua_harness.benches.robolab.server' not in (child/'cmdline').read_bytes(),'Active simulator child remains'
    except (FileNotFoundError,ProcessLookupError,PermissionError):pass
   os.kill(old['pid'],signal.SIGTERM)
   for _ in range(100):
    if not proc.exists() or not (proc/'cmdline').read_bytes():break
    time.sleep(.1)
   else:raise RuntimeError('Old daemon did not stop')
 env=os.environ.copy();env.update(PYTHONPATH=str(ROOT / 'src'),ROBOLAB_FAST_RUA_ROOT=os.environ.get('FAST_RUA_ROOT', str(ROOT.parent)),
  LD_PRELOAD=os.environ.get('ROBOLAB_NVRTC_PRELOAD', ''),
  PYTHONUNBUFFERED='1',ROBOLAB_FR3_JOINT_LIMITS='1')
 if os.environ.get('ROBOLAB_GRAPHICS_LIBDIR'):
  env['LD_LIBRARY_PATH']=os.environ['ROBOLAB_GRAPHICS_LIBDIR']+((':'+env['LD_LIBRARY_PATH']) if env.get('LD_LIBRARY_PATH') else '')
 log=ROOT/'results/robolab'/f'service-{a.name}-final-20261202.log';tls=Path(a.tls_dir)
 cmd=[os.environ.get('ROBOLAB_PYTHON', 'python'),'-m','rua_harness.benches.robolab.daemon','--bind',a.bind,'--port','27861','--record-root',str(ROOT/'results/robolab'),'--gpus',*map(str,range(8)),'--slots-per-gpu',str(a.slots_per_gpu),'--ca',str(tls/'ca.crt'),'--cert',str(tls/'server.crt'),'--key',str(tls/'server.key')]
 with log.open('ab') as f:child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 payload=dict(pid=child.pid,endpoint='tls://'+a.bind+':27861',log=str(log),slots=8*a.slots_per_gpu,slots_per_gpu=a.slots_per_gpu)
 info.write_text(json.dumps(payload));print(json.dumps(payload))
if __name__=='__main__':main()
