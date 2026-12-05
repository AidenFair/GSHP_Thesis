"""Run frozen diagnostic requests using an OpenAI-compatible external API."""
import argparse
import hashlib
import http.client
import json
import os
import re
import time
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path

import main as m
from tqdm import tqdm

SOURCE = m.ROOT / 'Code/Output/cross_engine_dual_top3_results_only_both_100_20261013'
EXPECTED_COUNTS = {}


class TerminalProgress:
    def __init__(self, rows, variant, stream=None, total=200):
        names = {'full': 'R1 full', 'no_cot': 'R1 full (no CoT prompt)',
                 'pure': 'Pure R1', 'vtmamba': 'VTMamba + R1',
                 'vtmamba_kb': 'VTMamba + KB + R1 (no RDA)'}
        self.bar = tqdm(total=total, initial=len(rows), desc=names[variant], unit='sample',
                        dynamic_ncols=True, ascii=True, file=stream or sys.stderr)
        self.stop = threading.Event()
        self.update_stats(rows)
        self.ticker = threading.Thread(target=self.refresh, daemon=True)
        self.ticker.start()

    def update_stats(self, rows):
        correct = sum(r['prediction'] == r['truth'] for r in rows)
        counts = ' '.join(f'{d}={sum(r["direction"] == d for r in rows)}/{EXPECTED_COUNTS[d]}'
                          for d in m.DIRECTIONS)
        self.bar.set_postfix_str(f'{counts} acc={correct/len(rows):.1%}'
                                if rows else 'Waiting for first response', refresh=False)
        self.bar.update(len(rows) - self.bar.n)
        self.bar.refresh()

    def refresh(self):
        while not self.stop.wait(1):
            self.bar.refresh()

    def close(self):
        self.stop.set()
        self.ticker.join(timeout=2)
        self.bar.close()


def setting(name):
    value = os.getenv(name)
    if value or os.name != 'nt':
        return value
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as registry:
            return winreg.QueryValueEx(registry, name)[0]
    except FileNotFoundError:
        return None


def without_cot(row):
    # Slice the frozen full prompt so observations, knowledge and candidate order stay identical.
    start = '\n\n你需要按照如下步骤来思考、权衡。\n\n第一步：'
    candidates = f"\n\n最终候选类别编号：{row['allowed']}。\n\n"
    evidence, found_start, tail = row['prompt'].partition(start)
    _, found_end, schema = tail.partition(candidates + '请你进行推理，最后输出JSON：\n')
    if not found_start or not found_end:
        raise ValueError(f"Unexpected frozen CoT or candidate section in request {row['id']}")
    return {**row, 'prompt': evidence + candidates + '请输出JSON：\n' + schema}


def ablate(requests, variant):
    if variant == 'no_cot':
        return [without_cot(row) for row in requests]
    knowledge = {}
    if variant == 'vtmamba_kb':
        knowledge = {r['id']: r for r in (json.loads(line) for line in
                     (m.KB/'Knowledge_Base.jsonl').read_text(encoding='utf-8-sig').splitlines())}
    catalogs = {}
    for row in m.read_json(m.PREVIOUS/'requests.json'):
        unit = row['direction'].split('to')[1]
        line = row['prompt'].split('目标机组允许类别：', 1)[1].split('\n', 1)[0]
        catalogs[unit] = {int(k): v for k, v in json.loads(line).items() if int(k) in range(6)}
    result = []
    for row in requests:
        unit = row['direction'].split('to')[1]
        parts = ['你是地源热泵诊断专家，请根据当前机组数据判断其工况类别。']
        if variant in ('vtmamba', 'vtmamba_kb'):
            prediction = '；'.join(f'类别{k}：{catalogs[unit][int(k)]}，置信度{v:.6%}' for k,v in row['top3'])
            parts.append(f'VTMamba输出结果：【{prediction}】')
        knowledge_ids = []
        if variant == 'vtmamba_kb':
            knowledge_ids = [f'{unit}_{kind}_class_{label}' for label, _ in row['top3']
                             for kind in ('data', 'evidence')]
            content = '\n\n'.join(f"来源：{key}；类型：{knowledge[key]['knowledge_type']}\n{knowledge[key]['content']}"
                                    for key in knowledge_ids)
            parts.append(f'相关知识：【{content}】')
            parts.append('请结合当前观测与提供的类别数据特征、直观证据进行比较。知识只覆盖VTMamba Top-3；未提供其他类别知识不代表排除其他类别。类别典型区间不是硬边界，不得混同于正常范围。')
        observation = '\n'.join(f'{k}：{v:.6g}' for k,v in row['observations'].items())
        parts.append(f'当前机组数据：【{unit}机组\n{observation}】')
        parts.append('当前机组具有的工况类别：【'+json.dumps(catalogs[unit],ensure_ascii=False)+'】')
        parts.append('请比较当前变量所支持的状态和各候选类别，区分明确依据与不确定判断。不要编造未提供的测点单位、数值基准或时间变化。')
        if variant in ('vtmamba', 'vtmamba_kb'):
            parts.append('VTMamba输出作为参考，可能出错；本轮为跨机组预测。核对其候选与当前观测是否一致，不因概率高就直接接受，也不因跨机组就自动否定。')
        parts.append('可从全部类别0～5中选择一个。请你进行推理，最后输出JSON：\n{"label_id":整数类别编号,"reason":"一句观测依据"}')
        result.append({**row, 'prompt':'\n\n'.join(parts), 'allowed':list(range(6)),
                       'knowledge_ids':knowledge_ids, 'rule_result':None, 'rule_top3':[], 'variant':variant})
    return result


def report(rows, variant):
    # The legacy reporter couples KB and rule metrics. No-RDA runs keep rule metrics disabled.
    m.report(rows)
    summary = m.read_json(m.OUT/'results.json')
    for row in summary:
        row['expected'] = EXPECTED_COUNTS.get(row['direction'], row['expected'])
        if variant in ('vtmamba_kb', 'no_cot'):
            row.update(use_knowledge_base=True, use_rule_engine=variant == 'no_cot', variant=variant)
            if variant == 'no_cot':
                row['use_cot_prompt'] = False
    m.save_json(m.OUT/'results.json', summary)
    m.pd.DataFrame([{k:v for k,v in row.items() if not k.startswith('confusion')}
                    for row in summary]).to_csv(m.OUT/'results.csv', index=False)
    timing = []
    for direction in [*m.DIRECTIONS, 'all']:
        values = [r['diagnosis_seconds'] for r in rows if 'diagnosis_seconds' in r
                  and (direction == 'all' or r['direction'] == direction)]
        if values:
            series = m.pd.Series(values)
            timing.append(dict(direction=direction, samples=len(values),
                               mean_seconds=float(series.mean()), median_seconds=float(series.median()),
                               p95_seconds=float(series.quantile(.95))))
    if timing:
        m.save_json(m.OUT/'timing.json', dict(
            scope='LLM diagnosis including network, retries and parsing; cached upstream modules excluded',
            results=timing))


def timed_diagnose(request):
    started = time.perf_counter()
    row = m.diagnose(None, request)
    row['diagnosis_seconds'] = time.perf_counter() - started
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default=setting('GSHP_API_BASE_URL'))
    parser.add_argument('--model', default=setting('GSHP_API_MODEL'))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--requests', type=Path, help='Frozen requests.json; defaults to the legacy 200 samples.')
    parser.add_argument('--variant', choices=['full', 'no_cot', 'pure', 'vtmamba', 'vtmamba_kb'], default='full')
    parser.add_argument('--workers', type=int, choices=range(1,5), default=4)
    parser.add_argument('--resume-transport-update', action='store_true')
    parser.add_argument('--run-name', help='Separate result folder; reuse the same name to resume.')
    parser.add_argument('--direction', choices=['both', '303to304', '304to303'], default='both')
    args = parser.parse_args()
    if args.run_name and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.run_name):
        parser.error('--run-name must use 1-64 letters, digits, underscores or hyphens, starting with a letter or digit.')
    source_file = (args.requests or SOURCE/'requests.json').resolve()
    requests = m.read_json(source_file)
    if not requests or len({r['id'] for r in requests}) != len(requests):
        parser.error('Frozen requests must be nonempty with unique IDs.')
    if any(r['direction'] not in ('303to304', '304to303') for r in requests):
        parser.error('Frozen requests contain an unsupported direction.')
    if args.requests is None:
        assert Counter(r['direction'] for r in requests) == {'303to304': 100, '304to303': 100}
    m.DIRECTIONS = ('303to304', '304to303') if args.direction == 'both' else (args.direction,)
    requests = [r for r in requests if r['direction'] in m.DIRECTIONS]
    total = len(requests)
    EXPECTED_COUNTS.clear()
    EXPECTED_COUNTS.update(Counter(r['direction'] for r in requests))
    if any(EXPECTED_COUNTS.get(d, 0) == 0 for d in m.DIRECTIONS):
        parser.error('No frozen samples for a requested direction.')
    if args.variant != 'full': requests = ablate(requests, args.variant)
    m.USE_VTMAMBA = args.variant != 'pure'
    m.USE_KNOWLEDGE = args.variant in ('full', 'no_cot')
    if args.prepare_only:
        print(json.dumps(dict(samples=total, directions=list(m.DIRECTIONS),
                             samples_per_direction=dict(EXPECTED_COUNTS),
                             source_requests_sha256=m.sha256(source_file),
                             variant=args.variant, configured=bool(args.base_url and args.model), api_called=False)))
        return
    key = setting('GSHP_API_KEY')
    if not args.base_url or not args.model or not key:
        parser.error('Configure GSHP_API_BASE_URL, GSHP_API_MODEL and GSHP_API_KEY before running.')
    base = args.base_url.rstrip('/')
    url = urllib.parse.urlsplit(base)
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        parser.error('Base URL must be HTTPS without embedded credentials, query or fragment.')
    name = re.sub(r'[^A-Za-z0-9_.-]', '_', args.model)
    tag = hashlib.sha256((base+'\n'+args.model).encode()).hexdigest()[:10]
    prefix = 'api_comparison_top3' if args.variant == 'full' else 'api_ablation_'+args.variant
    m.OUT = m.ROOT / f'Code/Output/{prefix}_{name}_{tag}'
    if args.run_name:
        m.OUT = m.OUT.with_name(m.OUT.name + '__' + args.run_name)
    if args.direction != 'both':
        m.OUT = m.OUT.with_name(m.OUT.name + '__' + args.direction)
    m.OUT.mkdir(parents=True, exist_ok=True)
    m.MODEL = args.model
    lock = (m.OUT/'run.lock').open('a+b')
    if os.name == 'nt':
        import msvcrt
        lock.write(b'0'); lock.flush(); lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    # Reject redirects so authorization cannot be forwarded to another host.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    def api(client, path, body=None, port=None):
        endpoint = base + path.removeprefix('/v1')
        data = json.dumps(body).encode('utf-8') if body is not None else None
        req = urllib.request.Request(endpoint, data=data, headers={
            'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        for attempt in range(5):
            try:
                with urllib.request.build_opener(NoRedirect()).open(req, timeout=900) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                message = exc.read().decode(errors='replace').replace(key, '[REDACTED]')
                if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                    raise RuntimeError(f'API HTTP {exc.code}: {message[:500]}') from None
                detail = f'HTTP {exc.code}'
            except (urllib.error.URLError, http.client.RemoteDisconnected,
                    http.client.IncompleteRead, ConnectionError, TimeoutError) as exc:
                if attempt == 4: raise
                detail = type(exc).__name__
            delay = min(5 * 2**attempt, 40)
            tqdm.write(f'Connection retry {attempt+1}/4: {detail}; waiting {delay}s', file=sys.stderr)
            time.sleep(delay)

    protocol = dict(model=args.model, base_url=base, samples=total, temperature=0, seed=0,
                    max_tokens=[4096, 8192], workers=args.workers,
                    source_requests_sha256=m.sha256(source_file),
                    runner_sha256=m.sha256(Path(__file__)), main_sha256=m.sha256(Path(m.__file__)),
                    note='Exact frozen prompts; no reference labels sent to API; provider token usage retained.')
    if args.requests is not None:
        protocol.update(variant=args.variant, samples_per_direction=dict(EXPECTED_COUNTS),
                        prompt_sha256=hashlib.sha256(json.dumps([r['prompt'] for r in requests],ensure_ascii=False).encode()).hexdigest())
        sampling_protocol = source_file.with_name('protocol.json')
        if sampling_protocol.exists():
            protocol['source_protocol_sha256'] = m.sha256(sampling_protocol)
    if args.variant != 'full':
        protocol.update(variant=args.variant,
                        prompt_sha256=hashlib.sha256(json.dumps([r['prompt'] for r in requests],ensure_ascii=False).encode()).hexdigest())
    if args.variant in ('pure', 'vtmamba'):
        protocol['note'] = f'Same frozen {total} samples and CORE18; all six labels allowed; no KB or engine content supplied.'
    if args.variant == 'no_cot':
        protocol.update(note='Frozen full-method prompts with the five-step reasoning instructions removed; same candidate union, evidence, JSON schema and inference parameters.',
                        use_vtmamba=True, use_knowledge_base=True, use_rule_engine=True, use_cot_prompt=False)
    if args.variant == 'vtmamba_kb':
        protocol.update(note=f'Same frozen {total} samples and CORE18; VTMamba Top3 plus target-unit data/evidence knowledge; all six labels allowed; no RDA outputs or candidates.',
                        knowledge_sha256=m.sha256(m.KB/'Knowledge_Base.jsonl'),
                        use_vtmamba=True, use_knowledge_base=True, use_rule_engine=False,
                        knowledge_selection='VTMamba Top3 only; no RAG, fixed-threshold rules or RDA candidate union')
    if args.direction != 'both':
        protocol.update(direction=args.direction)
        protocol['note'] = protocol['note'].replace('200 samples', '100 samples')
    old = m.OUT/'protocol.json'
    if old.exists() and m.read_json(old) != protocol:
        previous = m.read_json(old)
        invariant = lambda value: {k:v for k,v in value.items() if k != 'runner_sha256'}
        if not args.resume_transport_update or invariant(previous) != invariant(protocol):
            raise ValueError('Protocol changed; do not mix results in this output directory.')
        assert m.read_json(m.OUT/'requests.json') == requests, 'Saved experiment inputs changed'
        m.save_json(m.OUT/'transport_revision.json', dict(previous_runner_sha256=previous['runner_sha256'],
                    runner_sha256=protocol['runner_sha256'], change='Transport retry and terminal progress updates; prompts and inference parameters unchanged',
                    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    elif not old.exists():
        m.save_json(old, protocol)
    m.save_json(m.OUT/'requests.json', requests)
    m.api = api
    path = m.OUT/'responses.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    done = {r['id'] for r in rows}
    assert len(done) == len(rows) and done <= {r['id'] for r in requests}
    pending = [r for r in requests if r['id'] not in done]
    def status(state, **extra):
        m.save_json(m.OUT/'status.json', dict(state=state, pid=os.getpid(),
                    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), **extra))
    print(f'Model: {args.model}\nOutput: {m.OUT}\nSaved: {len(rows)}/{total}; remaining: {len(pending)}', flush=True)
    progress = TerminalProgress(rows, args.variant, total=total)
    try:
        status('api_running', model=args.model, completed=len(rows), total=total)
        with path.open('a', encoding='utf-8') as stream:
            def persist(row):
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stream.flush(); os.fsync(stream.fileno())
                rows.append(row)
                status('api_running', model=args.model, completed=len(rows), total=total,
                         valid=row['prediction'] is not None)
                progress.update_stats(rows)
                if len(rows) % 20 == 0: report(rows, args.variant)

            # Validate the endpoint with an actual experiment sample before concurrent calls.
            if pending:
                persist(timed_diagnose(pending.pop(0)))
            with ThreadPoolExecutor(args.workers) as pool:
                futures = [pool.submit(timed_diagnose, r) for r in pending]
                for future in as_completed(futures):
                    try: persist(future.result())
                    except Exception:
                        for f in futures: f.cancel()
                        raise
        report(rows, args.variant)
        assert len(rows) == total
        status('completed', model=args.model, completed=total, total=total)
    except Exception as exc:
        status('failed', error=str(exc).replace(key, '[REDACTED]'), completed=len(rows))
        raise
    finally:
        progress.close()
        lock.close()


if __name__ == '__main__':
    main()
