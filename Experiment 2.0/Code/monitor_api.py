"""Read-only, loopback-only progress dashboard for the R1 API experiment."""
import ctypes
import json
import os
import time
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'Output/api_comparison_top3_deepseek-ai_DeepSeek-R1_9bbae702e4'
ABLATION = '--ablation' in sys.argv


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def alive(pid):
    if not pid or os.name != 'nt': return None
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle: return False if ctypes.get_last_error() == 87 else None
    try:
        code = ctypes.c_ulong()
        return code.value == 259 if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) else None
    finally:
        kernel.CloseHandle(handle)


def snapshot(run=RUN):
    status = read_json(run / 'status.json')
    path = run / 'responses.jsonl'
    rows = []
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try: rows.append(json.loads(line))
            except ValueError: pass  # Ignore the line currently being appended.
    stats = []
    for direction in ('303to304', '304to303'):
        group = [r for r in rows if r['direction'] == direction]
        stats.append(dict(direction=direction, completed=len(group), total=100,
                          correct=sum(r['prediction']==r['truth'] for r in group),
                          invalid=sum(r['prediction'] is None for r in group)))
    conflicts = [r for r in rows if r.get('rule_result') and r['rule_result']['label_id'] is not None
                 and r['vtmamba'] != r['rule_result']['label_id']
                 and r['truth'] in (r['vtmamba'], r['rule_result']['label_id'])]
    usage = sum(a.get('usage', {}).get('total_tokens', 0) for r in rows for a in r['attempts'])
    return dict(now=time.time(), state=status.get('state', 'unknown'), pid=status.get('pid'),
                process_alive=alive(status.get('pid')), updated=status.get('utc'), error=status.get('error'),
                completed=len(rows), total=200, correct=sum(r['prediction']==r['truth'] for r in rows),
                invalid=sum(r['prediction'] is None for r in rows), directions=stats,
                last_result_at=path.stat().st_mtime if rows else None,
                conflict_n=len(conflicts), conflict_correct=sum(r['prediction']==r['truth'] for r in conflicts),
                recorded_tokens=usage, recent=[dict(id=r['id'], direction=r['direction'],
                truth=r['truth'], prediction=r['prediction'], correct=r['truth']==r['prediction'])
                for r in rows[-8:][::-1]])


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            if self.path == '/api/progress':
                data = {mode: snapshot(ROOT / f'Output/api_ablation_{mode}_deepseek-ai_DeepSeek-R1_9bbae702e4')
                        for mode in ('pure', 'vtmamba')} if ABLATION else snapshot()
                content = json.dumps(data, ensure_ascii=False).encode('utf-8')
                kind = 'application/json; charset=utf-8'
            elif self.path in ('/', '/index.html'):
                content = (ROOT / ('ablation_progress.html' if ABLATION else 'api_progress.html')).read_bytes()
                kind = 'text/html; charset=utf-8'
            else:
                self.send_error(404); return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers(); self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError): pass

    def log_message(self, *args): pass


if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    address = dict(url=f'http://127.0.0.1:{server.server_port}/', pid=os.getpid())
    destination = ROOT / 'Output/ablation_dashboard' if ABLATION else RUN
    destination.mkdir(exist_ok=True)
    (destination / 'dashboard.json').write_text(json.dumps(address), encoding='utf-8')
    print(json.dumps(address), flush=True)
    server.serve_forever()
