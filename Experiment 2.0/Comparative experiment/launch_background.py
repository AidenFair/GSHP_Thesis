"""Launch the local experiment queue independently of the terminal/app process.

Windows requires a launcher allowed to leave its parent job. Fail explicitly if
this is unavailable; do not silently fall back to an ephemeral child process.
"""
import argparse
import ctypes
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def process_alive(pid):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        if ctypes.get_last_error() == 87: return False
        raise OSError(ctypes.get_last_error(), f'Cannot safely inspect PID {pid}')
    try:
        code = ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return code.value == 259
    finally:
        kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    args, _ = parser.parse_known_args()
    if os.name != 'nt': raise RuntimeError('This launcher is Windows-specific')
    if not args.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_name):
        parser.error('Invalid run name')
    output = ROOT / 'Output' / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    queue = output / 'queue_status.json'
    if queue.exists():
        state = json.loads(queue.read_text(encoding='utf-8'))
        pids = [state['pid']] if state['state'] in ('running', 'interrupted') else []
        pids += [j['pid'] for j in state['jobs'] if j['state'] == 'running' and j.get('pid')]
        for pid in pids:
            if process_alive(pid): raise RuntimeError(f'Existing queue/worker PID {pid} is still alive; not launching a duplicate')
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_BREAKAWAY_FROM_JOB
    with (output / 'runner_detached.stdout.log').open('a', encoding='utf-8') as stdout, \
         (output / 'runner_detached.stderr.log').open('a', encoding='utf-8') as stderr:
        process = subprocess.Popen([sys.executable, '-s', '-u', str(ROOT / 'run_all.py'), *sys.argv[1:]],
                                   cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   creationflags=flags, close_fds=True,
                                   env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'})
    record = dict(pid=process.pid, run_name=args.run_name, python=sys.executable,
                  started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  mode='windows_detached_breakaway', automation_id='automation')
    (output / 'launch.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record), flush=True)


if __name__ == '__main__': main()
