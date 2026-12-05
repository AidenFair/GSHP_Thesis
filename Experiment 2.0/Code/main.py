"""Local VTMamba + KB2 experiment; remote SSH connection carries vLLM HTTP only."""
import os, sys, json, re, time, http.client, argparse
import site
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code/.venv/Lib/site-packages"))
site.addsitedir(str(ROOT / "Code/.venv/Lib/site-packages"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Knowledge_Base/scripts"))
from Knowledge_Engine import KnowledgeEngine
import numpy as np
import pandas as pd
import torch
import paramiko
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from Code.data import CORE, load_frame, resolve_csv
from Code.train_VTMamba import sha256, save_json, read_json

PREVIOUS = ROOT / "Code/Output/vtmamba_kb2_32b_150_20261012"
USE_VTMAMBA, USE_KNOWLEDGE = True, True
OUT = ROOT / "Code/Output/cross_engine_dual_top3_results_only_both_100_20261013"
DIRECTIONS = ("303to304", "304to303")
TOTAL = 200
KB = ROOT / "Knowledge_Base"
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
N, SEED, WORKERS = 100, 0, 4
HOST = os.getenv("GSHP_SSH_HOST", "u3ssh.casdao.com")
SSH_PORT = int(os.getenv("GSHP_SSH_PORT", "54635"))
VLLM_PORT = int(os.getenv("GSHP_VLLM_PORT", "8012"))


COT_PROMPT = '你需要按照如下步骤来思考、权衡。\n\n第一步：明确一致与冲突\n比较两侧首选类别和Top-3候选，区分首选一致、排序不同和候选不重合。一致不代表一定正确，冲突也不代表必有一方正确。最终只能从两侧候选的并集中选择，类别编号与名称以候选和相关知识为准。\n\n第二步：理解分歧的可能来源\nVTMamba和规则引擎使用不同的判断方式，可能对同一样本给出不同结果。本轮是跨机组任务，模型学到的模式可能与目标机组特征不一致，知识中的类别特征也可能重叠。这些只是可能原因，需要用当前观测和相关知识核验。规则引擎仅提供候选结果，不能据此推断其内部触发条件、阈值、分数或运算过程；不得凭单条样本断言域偏移或编造时间变化。\n\n第三步：独立核对候选知识\n对两侧候选逐一比较当前数据与目标机组知识，将观测分为支持、不匹配、无法判断。VTMamba置信度只作为模型判断的参考，规则候选排序也不代表已证实的正确性，不默认偏向任何一方。缺少数值基准时明确无法核验，不编造正常范围、单位或设备机理。\n\n第四步：用区分证据解释分歧\n针对冲突类别，选取最多三个真正能区分类别的变量，对各候选使用相同标准，比较当前数值更符合哪一类。共有特征不能决定胜负，原始变量与派生量、重复出现的同一证据不能重复计票。正常范围用于相对高低，类别P10–P90用于典型分布匹配，二者不得混用；类别区间外不能单独排除该类。用具体观测说明哪一侧候选与知识更吻合、哪一侧存在不匹配；若知识不足以解释分歧，明确保留不确定性，不猜测引擎内部原因。\n\n第五步：综合选择\n选择在关键区分变量上得到更明确支持、重要不匹配更少的候选。若两侧首选都缺乏支持，继续比较并集中的其他类别；若证据接近，综合候选排序和已有观测作出谨慎选择，不把不确定判断写成确定机理。reason用一句话给出关键观测及其为何更支持所选类别；有冲突时简要说明为何没有采用另一首选，无需复述以上步骤。'


def status(state, **extra):
    row = dict(state=state, pid=os.getpid(), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra)
    save_json(OUT / "status.json", row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


def prepare():
    old_protocol = read_json(PREVIOUS / "protocol.json")
    original = [r for r in read_json(PREVIOUS / "requests.json") if r["direction"] in DIRECTIONS]
    assert len(original) == 300 and len({r["id"] for r in original}) == 300
    frames = {}
    # Class names are the task output schema, retained even when KB is isolated.
    catalogs = {}
    for item in original:
        unit = item["direction"].split("to")[1]
        text = item["prompt"].split("目标机组允许类别：", 1)[1].split("\n", 1)[0]
        catalogs[unit] = {int(k): v for k, v in json.loads(text).items()}
    for unit in catalogs:
        assert sha256(resolve_csv(unit)) == old_protocol["data"][unit]
        if USE_VTMAMBA:
            assert sha256(ROOT / f"Model/VTMamba/VTMamba_{unit}.pt") == old_protocol["weights"][unit]
        frames[unit] = load_frame(unit)
        catalogs[unit] = {k: v for k, v in catalogs[unit].items() if k != 7}
    selected = []
    train = ROOT / "Code/Output/local_llm_vtmamba_20261012"
    for direction in DIRECTIONS:
        unit = direction.split("to")[1]
        group = [r for r in original if r["direction"] == direction and r["truth"] != 7]
        rng = np.random.default_rng(SEED + int(unit))
        sizes = np.full(6, N // 6)
        sizes[rng.permutation(6)[:N % 6]] += 1
        chosen = []
        for label in range(6):
            pool = [r for r in group if r["truth"] == label]
            chosen += [pool[int(i)] for i in rng.choice(len(pool), int(sizes[label]), replace=False)]
        rng.shuffle(chosen)
        endpoints = np.array([r["endpoint"] for r in chosen])
        split = np.load(train / f"split_{unit}.npz")
        assert set(endpoints) <= set(split["test"])
        assert all(not split["raw_train_mask"][endpoints-offset].any() for offset in range(30))
        table = frames[unit].iloc[endpoints][["original_row_id", "Timestamp", "label_id_clean"]].copy()
        table.insert(0, "endpoint", endpoints)
        table.to_csv(OUT / f"samples_{unit}.csv", index=False, encoding="utf-8-sig")
        selected += chosen
    original = selected
    engine = KnowledgeEngine() if USE_KNOWLEDGE else None
    if USE_KNOWLEDGE and not USE_VTMAMBA:
        raise ValueError("Top-3 knowledge selection requires VTMamba; use both modules or also isolate Knowledge_Base.")
    records = {r["id"]: r for r in (json.loads(line) for line in
        (KB / "Knowledge_Base.jsonl").read_text(encoding="utf-8-sig").splitlines())} if USE_KNOWLEDGE else {}
    protocol = {**old_protocol, "targets": list(DIRECTIONS), "total": TOTAL,
        "change": "Same 200 samples; VTMamba Top3 union rule Top3; rule labels only; knowledge-based conflict comparison.",
        "control_requests_sha256": sha256(ROOT / "Code/Output/cross_engine_vtmamba32b_both_100_20261013/requests.json"),
        "samples_per_direction": N, "engine_sha256": sha256(KB / "scripts/Knowledge_Engine.py"),
        "engine_sources": engine.hashes if engine else None, "engine_settings": engine.settings if engine else None,
        "sampling": "100 per direction, stratified 16/17 per common class from original held-out cached observations; seed0; no accuracy-based selection",
        "excluded_classes": [7], "evaluation_labels": list(range(6)),
        "candidate_rule": "Remove class7; original unnormalized VTMamba probabilities; final candidates are VTMamba Top3 union rule Top3; rule accepted verdict first, remaining by knowledge score; engine independently compares all 6 common classes",
        "knowledge_sha256": sha256(KB / "Knowledge_Base.jsonl") if USE_KNOWLEDGE else None,
        "index_sha256": None,
        "use_vtmamba": USE_VTMAMBA, "use_knowledge_base": USE_KNOWLEDGE,
        "direction_note": "Without VTMamba, direction names only identify previous sample groups; no source model participates.",
        "observations": "Current CORE18 values; rule output contains only Top3 label IDs and names; no engine internals or sample labels sent.",
        "knowledge": "Target-unit data features plus intuitive evidence for union of VTMamba Top3 and rule Top3; no RAG or fixed profile" if USE_KNOWLEDGE else "Isolated: no retrieval, profile or normal reference",
        "features": CORE, "trust_rule": "high for same-unit inference; low for cross-unit inference; user-defined domain rule",
        "previous_run": PREVIOUS.name, "previous_requests_sha256": sha256(PREVIOUS / "requests.json"),
        "retrieval_sha256": None,
        "code_sha256": {"Code/main.py": sha256(Path(__file__))}}
    if (OUT / "protocol.json").exists() and read_json(OUT / "protocol.json") != protocol:
        raise ValueError("Protocol changed: choose another output directory")
    save_json(OUT / "protocol.json", protocol)
    requests = [build_request(item, frames, catalogs, engine, records) for item in original]
    assert all(sum(r["direction"] == d for r in requests) == N for d in DIRECTIONS)
    save_json(OUT / "requests.json", requests)
    return requests


def build_request(item, frames, catalogs, engine, records):
    """Build one request using the existing full-method evidence and prompt."""
    source, unit = item["direction"].split("to")
    row = frames[unit].iloc[item["endpoint"]]
    assert int(row.label_id_clean) == item["truth"]
    top3 = sorted(((k, v) for k, v in item["probabilities"].items() if int(k) in range(6)), key=lambda pair: -pair[1])[:3] if USE_VTMAMBA else []
    trust = ("高" if source == unit else "低") if USE_VTMAMBA else None
    prediction = "；".join(f"{catalogs[source][int(label)]}，置信度{prob:.6%}" for label, prob in top3)
    values = {name: float(row[name]) for name in CORE}
    rule = engine.predict(values, unit, list(range(6))) if engine else None
    allowed = [int(k) for k, _ in top3] if USE_VTMAMBA else list(range(6))
    rule_top3 = []
    if rule:
        ranked = rule["rankings"]
        ordered = ([r for r in ranked if r["label_id"] == rule["label_id"]]
                   + [r for r in ranked if r["label_id"] != rule["label_id"]])
        rule_top3 = ordered[:3]
        allowed = list(dict.fromkeys(allowed + [r["label_id"] for r in rule_top3]))
    matches, missing = [], []
    if USE_KNOWLEDGE:
        for label in map(str, allowed):
            if int(label) not in catalogs[unit]:
                missing.append(label)
                continue
            for kind in ("data", "evidence"):
                key = f"{unit}_{kind}_class_{label}"
                if key not in records: raise ValueError(f"Missing knowledge record: {key}")
                matches.append(records[key])
    knowledge = "\n\n".join(f"来源：{m['id']}；类型：{m['knowledge_type']}\n{m['content']}" for m in matches)
    if missing:
        knowledge += "\n" + "；".join(f"VTMamba候选类别{label}不属于目标机组{unit}的类别清单，无对应目标机组知识。" for label in missing)
    values = {name: float(row[name]) for name in CORE}
    assert all(np.isfinite(v) for v in values.values())
    observation = "\n".join(f"{name}：{value:.6g}" for name, value in values.items())
    parts = ["你是地源热泵诊断专家，你要结合知识库已知知识，判断当前地源热泵处于什么工况类别，从VTMamba和规则引擎给出的候选结果里选出你认为正确的一项。"]
    if USE_VTMAMBA: parts.append(f"VTMamba输出结果：【{prediction}】")
    if rule:
        handoff = [dict(label_id=r["label_id"], name=catalogs[unit][r["label_id"]]) for r in rule_top3]
        parts.append("规则引擎输出结果：【" + json.dumps(handoff, ensure_ascii=False) + "】")
    if USE_KNOWLEDGE: parts.append(f"相关知识：【{knowledge}】")
    parts.append(f"当前机组数据：【{unit}机组\n{observation}】")
    parts.append(COT_PROMPT)
    parts.append(f"最终候选类别编号：{allowed}。")
    parts.append('请你进行推理，最后输出JSON：\n{"label_id":整数类别编号,"reason":"一句观测依据"}')
    record = {k: item[k] for k in ("id", "direction", "endpoint", "truth", "allowed")}
    record["allowed"] = allowed
    record["rule_result"] = rule
    record["rule_top3"] = [r["label_id"] for r in rule_top3]
    if USE_VTMAMBA: record.update(vtmamba=int(top3[0][0]), top3=top3, trust=trust)
    return {**record, "knowledge_ids": [m["id"] for m in matches], "missing_knowledge_classes": missing, "observations": values, "prompt": "\n\n".join(parts)}


def connect():
    client = paramiko.SSHClient()
    client.load_host_keys(str(ROOT / "Code/Output/tmp/cloud-gpu_known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(HOST, port=SSH_PORT, username="root", password=os.environ["GSHP_SSH_PASSWORD"],
                   look_for_keys=False, allow_agent=False, timeout=30, banner_timeout=30, auth_timeout=30)
    client.get_transport().set_keepalive(20)
    return client


def api(client, path, body=None, port=None):
    port = VLLM_PORT if port is None else port
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    connection.sock = client.get_transport().open_channel("direct-tcpip", ("127.0.0.1", port), ("127.0.0.1", 0), timeout=30)
    connection.sock.settimeout(900)
    try:
        connection.request("POST" if body else "GET", path,
                           json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read().decode()
        if response.status != 200: raise RuntimeError(f"vLLM HTTP {response.status}: {data[:250]}")
        return json.loads(data)
    finally: connection.close()


def parse(text, allowed):
    if "</think>" in text: text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text: return None
    for match in reversed(list(re.finditer(r'\{[^{}]*"label_id"\s*:[^{}]*\}', text, re.S))):
        try:
            label = json.loads(match.group())["label_id"]
            if type(label) is int and label in allowed: return label
        except (ValueError, KeyError): pass


def diagnose(client, item):
    attempts = []
    for budget in (4096, 8192):
        try:
            # Only the prompt crosses SSH; reference truth stays local.
            result = api(client, "/v1/chat/completions", dict(model=MODEL,
                messages=[dict(role="user", content=item["prompt"])], temperature=0, seed=SEED, max_tokens=budget))
            choice = result["choices"][0]
            label = parse(choice["message"].get("content") or "", item["allowed"]) if choice["finish_reason"] == "stop" else None
            attempts.append(result)
            if label is not None: return {**item, "prediction": label, "attempts": attempts}
        except Exception as exc: attempts.append(dict(error=f"{type(exc).__name__}: {exc}"))
    if all("error" in attempt for attempt in attempts):
        raise ConnectionError(str(attempts[-1]["error"]))
    return {**item, "prediction": None, "attempts": attempts}


def report(rows):
    summary = []
    for direction in DIRECTIONS:
        group = [r for r in rows if r["direction"] == direction]
        if not group: continue
        truth = [r["truth"] for r in group]
        pred = [r["prediction"] if r["prediction"] is not None else -1 for r in group]
        labels = list(range(6))
        summary.append(dict(direction=direction, completed=len(group), expected=N,
            use_vtmamba=USE_VTMAMBA, use_knowledge_base=USE_KNOWLEDGE,
            top3_coverage=sum(r["truth"] in [int(k) for k, _ in r["top3"]] for r in group)/len(group) if USE_VTMAMBA else None,
            candidate_coverage=sum(r["truth"] in r["allowed"] for r in group)/len(group),
            rule_accuracy=sum(r["rule_result"]["label_id"] == r["truth"] for r in group)/len(group) if USE_KNOWLEDGE else None,
            vtmamba_accuracy=accuracy_score(truth, [r["vtmamba"] for r in group]) if USE_VTMAMBA else None,
            combined_accuracy=accuracy_score(truth, pred), macro_f1=f1_score(truth, pred, labels=labels, average="macro", zero_division=0),
            invalid=sum(p == -1 for p in pred), confusion_labels=[-1]+labels,
            confusion_matrix=confusion_matrix(truth, pred, labels=[-1]+labels).tolist()))
    save_json(OUT / "results.json", summary)
    pd.DataFrame([{k:v for k,v in r.items() if not k.startswith("confusion")} for r in summary]).to_csv(OUT / "results.csv", index=False)


def main():
    global USE_VTMAMBA, USE_KNOWLEDGE, OUT
    parser = argparse.ArgumentParser(description="Local diagnosis with independent module ablation switches")
    parser.add_argument("--isolate-vtmamba", action="store_true", help="Exclude VTMamba predictions and confidence")
    parser.add_argument("--isolate-knowledge-base", action="store_true", help="Exclude retrieved knowledge and fixed references")
    parser.add_argument("--prepare-only", action="store_true", help="Validate and save prompts without calling models")
    args = parser.parse_args()
    USE_VTMAMBA, USE_KNOWLEDGE = not args.isolate_vtmamba, not args.isolate_knowledge_base
    if USE_KNOWLEDGE and not USE_VTMAMBA:
        parser.error("Top-3 knowledge selection requires VTMamba; cannot isolate only VTMamba in this strategy.")
    mode = "both" if USE_VTMAMBA and USE_KNOWLEDGE else "vtmamba_only" if USE_VTMAMBA else "kb_only" if USE_KNOWLEDGE else "neither"
    OUT = ROOT / f"Code/Output/cross_engine_dual_top3_results_only_{mode}_100_20261013"
    OUT.mkdir(parents=True, exist_ok=True)
    import msvcrt
    lock = (OUT / "run.lock").open("a+b")
    if lock.seek(0, 2) == 0: lock.write(b"0"); lock.flush()
    lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    client = None
    try:
        if args.prepare_only:
            torch.set_num_threads(4)
            prepare()
            status("prepared_not_started", completed=0, total=TOTAL)
            return
        torch.set_num_threads(4)
        requests = prepare()
        status("connecting", total=TOTAL)
        client = connect()
        assert MODEL in [m["id"] for m in api(client, "/v1/models")["data"]]
        path = OUT / "responses.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
        done = {r["id"] for r in rows}
        assert len(done) == len(rows) and done <= {r["id"] for r in requests}
        pending = [r for r in requests if r["id"] not in done]
        status("llm_running", completed=len(rows), total=TOTAL)
        with path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(WORKERS) as pool:
            futures = [pool.submit(diagnose, client, r) for r in pending]
            for future in as_completed(futures):
                try: row = future.result()
                except Exception:
                    for pending_future in futures: pending_future.cancel()
                    raise
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n"); stream.flush(); os.fsync(stream.fileno())
                status("llm_running", completed=len(rows), total=TOTAL, last_id=row["id"], valid=row["prediction"] is not None)
                if len(rows) % 20 == 0: report(rows)
        report(rows)
        assert len(rows) == TOTAL
        status("completed", completed=TOTAL, total=TOTAL)
    except BaseException as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}"); raise
    finally:
        if client: client.close()
        lock.close()


if __name__ == "__main__": main()
