"""Run independent experiments sequentially, with durable logs and queue status."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
METHODS = ("TCDF_CAN", "AWA_Ensemble", "Graph_UDA", "TCA_SVM_AD", "HDS_DANN")

def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Additional training options are forwarded to each method.')
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument('--direction', choices=('both', '303to304', '304to303'), default='both')
    parser.add_argument('--run-name', default=time.strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--resume', action='store_true', help='Skip completed jobs in the same queue')
    args, remaining = parser.parse_known_args()
    if not args.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_name):
        parser.error('Invalid run-name')
    queue = ROOT / 'Output' / args.run_name
    queue.mkdir(parents=True, exist_ok=True)
    lock = (queue / 'runner.lock').open('a+b')
    if lock.seek(0, 2) == 0:
        lock.write(b'0'); lock.flush()
    lock.seek(0)
    if os.name == 'nt':
        import ctypes
        import msvcrt
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        # Temporary execution request, automatically cleared at process exit.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    directions = ('303to304', '304to303') if args.direction == 'both' else (args.direction,)
    state = dict(run_name=args.run_name, pid=os.getpid(), state='running', arguments=remaining,
                 started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), jobs=[])
    for method in args.methods:
        for direction in directions:
            state['jobs'].append(dict(method=method, direction=direction, state='pending'))
    path = queue / 'queue_status.json'
    if path.exists() and not args.resume:
        raise FileExistsError('Queue already exists; use a new run name or --resume')
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous['arguments'] != remaining:
            raise ValueError('Resume arguments differ from the original queue')
    write_json(path, state)
    try:
        for job in state['jobs']:
            method, direction = job['method'], job['direction']
            metrics = ROOT / method / 'Output' / args.run_name / direction / 'metrics.json'
            if metrics.exists():
                if not args.resume:
                    raise FileExistsError(f'Existing result: {metrics}')
                job.update(state='completed', reused=True)
                write_json(path, state)
                continue
            command = [sys.executable, '-s', '-u', str(ROOT / method / 'run.py'),
                       '--direction', direction, '--run-name', args.run_name, *remaining]
            logfile = queue / f'{method}_{direction}.log'
            job.update(state='running', log=str(logfile), started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            print(f'\nRunning {method} {direction}', flush=True)
            started = time.monotonic()
            with logfile.open('a', encoding='utf-8') as stream:
                child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                                         creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                                         env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'})
                job['pid'] = child.pid
                write_json(path, state)
                for line in child.stdout:
                    stream.write(line); stream.flush()
                    print(line, end='', flush=True)
                code = child.wait()
            job.update(state='completed' if code == 0 and metrics.exists() else 'failed',
                       return_code=code, wall_seconds=time.monotonic() - started,
                       finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            write_json(path, state)
        state['state'] = 'completed' if all(j['state'] == 'completed' for j in state['jobs']) else 'completed_with_failures'
        state['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(path, state)
        subprocess.run([sys.executable, str(ROOT / 'summarize.py'), '--run-name', args.run_name], cwd=ROOT, check=True)
    except BaseException as exc:
        state.update(state='interrupted', error=f'{type(exc).__name__}: {exc}')
        write_json(path, state)
        raise
    finally:
        if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.close()


if __name__ == '__main__':
    main()
