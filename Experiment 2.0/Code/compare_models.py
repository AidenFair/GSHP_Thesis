"""Local sequential model comparison; remote host downloads weights and serves vLLM only."""
import json, os, re, shlex, time, hashlib, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import main as m

SOURCE = m.ROOT / 'Code/Output/cross_engine_dual_top3_results_only_both_100_20261013'
BASE = m.ROOT / 'Code/Output/model_comparison_top3_20261013'
PYTHON = '/root/miniconda3/envs/vllm/bin/python'
MODELS = [
    ('DeepSeek-R1-Distill-Qwen-14B', 16384),
    ('DeepSeek-R1-Distill-Qwen-7B', 16384),
    ('DeepSeek-R1-Distill-Qwen-1.5B', 16384),
    ('gemma-2-27b-it', 8192),
    ('gemma-2-9b-it', 8192),
    ('gemma-2-2b-it', 8192),
]


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    for attempt in range(30):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 29: raise
            time.sleep(1)


def state(stage, **values):
    value = dict(stage=stage, pid=os.getpid(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values)
    save(BASE / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def remote(client, command):
    _, out, err = client.exec_command(command, timeout=60)
    text, error = out.read().decode(errors='replace'), err.read().decode(errors='replace')
    if out.channel.recv_exit_status():
        raise RuntimeError((text + error)[-2000:])
    return text.strip()


def remote_python(client, code):
    return remote(client, PYTHON + ' -c ' + shlex.quote(code))


def stop_service(client):
    # Stop only the vLLM API server on our experimental port and its descendants.
    remote_python(client, '''import os,signal,time
from pathlib import Path
procs={}
for p in Path('/proc').glob('[0-9]*'):
 try:
  cmd=(p/'cmdline').read_bytes().split(b'\\0'); stat=(p/'stat').read_text().split(') ',1)[1].split()
  procs[int(p.name)]=(int(stat[1]),cmd)
 except (OSError,ValueError): pass
roots={pid for pid,(_,cmd) in procs.items() if b'vllm.entrypoints.openai.api_server' in cmd and b'8012' in cmd}
targets=set(roots)
while True:
 more={pid for pid,(parent,_) in procs.items() if parent in targets}
 if more<=targets: break
 targets |= more
for sig in (signal.SIGTERM,signal.SIGKILL):
 for pid in targets:
  try: os.kill(pid,sig)
  except ProcessLookupError: pass
 time.sleep(3)
print('stopped',sorted(targets))''')


def start_service(client, name, context):
    stop_service(client)
    path = '/root/GSHP_Agent/Model/' + name
    remote_python(client, f'''import json,pathlib
p=pathlib.Path({path!r}); assert (p/'config.json').exists()
idx=p/'model.safetensors.index.json'
files=set(json.loads(idx.read_text())['weight_map'].values()) if idx.exists() else {{'model.safetensors'}}
assert all((p/f).is_file() and (p/f).stat().st_size>0 for f in files), 'Missing weights'
print('weights verified')''')
    log = '/root/GSHP_Agent/logs/compare_' + name + '_20261013.log'
    args = [PYTHON, '-m', 'vllm.entrypoints.openai.api_server', '--model', path,
            '--served-model-name', name, '--host', '127.0.0.1', '--port', '8012',
            '--max-model-len', str(context), '--max-num-seqs', '4', '--gpu-memory-utilization', '.92',
            '--enforce-eager', '--generation-config', 'vllm']
    pid = remote(client, 'nohup env VLLM_USE_FLASHINFER_SAMPLER=0 ' + shlex.join(args)
                 + ' > ' + shlex.quote(log) + ' 2>&1 < /dev/null & echo $!')
    state('loading_model', model=name, remote_pid=pid)
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        try:
            if name in [x['id'] for x in m.api(client, '/v1/models')['data']]:
                return dict(pid=pid, log=log, args=args)
        except Exception:
            pass
        time.sleep(10)
        alive = remote(client, f'kill -0 {int(pid)} 2>/dev/null && echo alive || echo stopped')
        if alive != 'alive':
            raise RuntimeError(remote(client, 'tail -n 35 ' + shlex.quote(log)))
    raise TimeoutError('vLLM startup: ' + remote(client, 'tail -n 35 ' + shlex.quote(log)))


def infer(client, record, context):
    attempts = []
    available = context - record['prompt_tokens'] - 8
    for budget in sorted({min(4096, available), min(8192, available)}):
        try:
            result = m.api(client, '/v1/chat/completions', dict(model=m.MODEL,
                messages=[dict(role='user', content=record['prompt'])], temperature=0, seed=0, max_tokens=budget))
            choice = result['choices'][0]
            label = m.parse(choice['message'].get('content') or '', record['allowed']) if choice['finish_reason'] == 'stop' else None
            attempts.append(dict(request_max_tokens=budget, response=result))
            if label is not None:
                return {**record, 'prediction': label, 'attempts': attempts}
        except Exception as exc:
            attempts.append(dict(error=f'{type(exc).__name__}: {exc}', request_max_tokens=budget))
    if all('error' in a for a in attempts):
        raise ConnectionError(attempts[-1]['error'])
    return {**record, 'prediction': None, 'attempts': attempts}


def summarize():
    result = []
    for name, _ in MODELS:
        path = BASE / name / 'responses.jsonl'
        if not path.exists(): continue
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        for direction in m.DIRECTIONS:
            group = [r for r in rows if r['direction'] == direction]
            if not group: continue
            conflicts = [r for r in group if r['rule_result']['label_id'] is not None
                         and r['vtmamba'] != r['rule_result']['label_id']
                         and r['truth'] in (r['vtmamba'], r['rule_result']['label_id'])]
            result.append(dict(model=name, direction=direction, completed=len(group),
                accuracy=sum(r['prediction']==r['truth'] for r in group)/len(group),
                invalid=sum(r['prediction'] is None for r in group), conflict_n=len(conflicts),
                conflict_correct=sum(r['prediction']==r['truth'] for r in conflicts)))
    save(BASE/'comparison.json', result)
    m.pd.DataFrame(result).to_csv(BASE/'comparison.csv', index=False)


def run_model(client, name, context, requests):
    m.OUT = BASE / name; m.OUT.mkdir(exist_ok=True)
    m.MODEL = name
    path = m.OUT/'responses.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    done = {r['id'] for r in rows}
    assert len(done)==len(rows) and done <= {r['id'] for r in requests}
    if len(rows)==len(requests):
        m.report(rows); summarize()
        save(m.OUT/'status.json', dict(state='completed',completed=len(rows),total=200))
        return
    service = start_service(client, name, context)
    pending = []
    for record in requests:
        if record['id'] in done: continue
        tokens = m.api(client, '/tokenize', dict(model=name, messages=[dict(role='user', content=record['prompt'])], add_generation_prompt=True))['count']
        if context-tokens-8 < 256: raise ValueError(f'Prompt exceeds context budget: {record["id"]}, {tokens}')
        pending.append({**record, 'prompt_tokens': tokens})
    save(m.OUT/'protocol.json', dict(model=name, context=context, temperature=0, seed=0,
        max_tokens='min(4096, remaining context), retry min(8192, remaining context); no input truncation',
        source_requests_sha256=hashlib.sha256((SOURCE/'requests.json').read_bytes()).hexdigest(),
        prompt_tokens_min=min(r['prompt_tokens'] for r in pending), prompt_tokens_max=max(r['prompt_tokens'] for r in pending),
        service=service))
    save(m.OUT/'requests.json', requests)
    state('running', model=name, completed=len(rows), total=200)
    with path.open('a',encoding='utf-8') as stream, ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(infer, client, r, context) for r in pending]
        for future in as_completed(futures):
            try: row=future.result()
            except Exception:
                for f in futures: f.cancel()
                raise
            stream.write(json.dumps(row, ensure_ascii=False)+'\n'); stream.flush(); os.fsync(stream.fileno())
            rows.append(row)
            state('running', model=name, completed=len(rows), total=200, valid=row['prediction'] is not None)
            if len(rows)%20==0: m.report(rows); summarize()
    m.report(rows); summarize()
    save(m.OUT/'status.json', dict(state='completed',completed=len(rows),total=200))


def main():
    BASE.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock=(BASE/'run.lock').open('a+b'); lock.write(b'0'); lock.flush(); lock.seek(0)
    while True:
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            break
        except OSError:
            if '--wait' not in sys.argv: raise
            time.sleep(10)
    requests=json.loads((SOURCE/'requests.json').read_text(encoding='utf-8'))
    assert len(requests)==200
    plan=dict(models=MODELS,source=str(SOURCE),samples_per_direction=100,
              runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              main_sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest())
    if (BASE/'plan.json').exists():
        save(BASE/'resume_plan.json',plan)
    else:
        save(BASE/'plan.json',plan)
    failures={}
    for name,context in MODELS:
        client=None
        try:
            client=m.connect(); run_model(client,name,context,requests)
        except Exception as exc:
            failures[name]=f'{type(exc).__name__}: {exc}'
            state('model_failed',model=name,error=failures[name])
            save(BASE/'failures.json',failures)
        finally:
            if client: client.close()
    save(BASE/'failures.json',failures)
    state('completed_with_failures' if failures else 'completed',failures=failures)
    lock.close()


if __name__=='__main__': main()
