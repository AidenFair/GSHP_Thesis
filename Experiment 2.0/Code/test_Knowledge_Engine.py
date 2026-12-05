"""Local KB-engine evaluation on the saved balanced, held-out cross-unit samples.

Standalone modes use target-unit knowledge, not a transferred trained engine.
No VTMamba candidate filtering, LLM or network calls.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import site

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code/.venv/Lib/site-packages"))
site.addsitedir(str(ROOT / "Code/.venv/Lib/site-packages"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Knowledge_Base/scripts"))
import numpy as np
from Code.data import CORE, load_frame, resolve_csv
from Knowledge_Engine import KnowledgeEngine


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000, help="Samples per target unit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "Code/Output/knowledge_engine_1000_20261013")
    args = parser.parse_args()
    if args.samples < 6: parser.error("At least 6 samples are needed to cover all classes")
    args.output.mkdir(parents=True, exist_ok=True)
    train = ROOT / "Code/Output/local_llm_vtmamba_20261012"
    training = json.loads((train / "protocol.json").read_text(encoding="utf-8"))
    requests, counts, data_hashes, split_hashes = [], {}, {}, {}
    for unit in ("303", "304"):
        data_hashes[unit] = sha(resolve_csv(unit))
        assert data_hashes[unit] == training["data_sha256"][unit]
        frame = load_frame(unit)
        split_path = train / f"split_{unit}.npz"
        split_hashes[unit] = sha(split_path)
        split = np.load(split_path)
        endpoints = split["test"]
        rng = np.random.default_rng(args.seed + int(unit))
        sizes = np.full(6, args.samples // 6)
        sizes[rng.permutation(6)[:args.samples % 6]] += 1
        truth = frame.label_id_clean.to_numpy()
        selected = np.concatenate([rng.choice(endpoints[truth[endpoints] == k], int(sizes[k]), replace=False) for k in range(6)])
        rng.shuffle(selected)
        assert len(set(selected)) == args.samples
        assert all(not split["raw_train_mask"][selected-offset].any() for offset in range(30))
        counts[unit] = {str(k): int(sizes[k]) for k in range(6)}
        direction = "303to304" if unit == "304" else "304to303"
        for endpoint in selected:
            row = frame.iloc[int(endpoint)]
            requests.append(dict(id=f"{direction}:{int(endpoint)}", direction=direction, endpoint=int(endpoint),
                                 truth=int(row.label_id_clean), observations={f: float(row[f]) for f in CORE}))
    assert len(requests) == len({r["id"] for r in requests}) == 2 * args.samples
    sample_path = args.output / "samples.json"
    sample_path.write_text(json.dumps(requests, ensure_ascii=False, indent=2), encoding="utf-8")
    engine = KnowledgeEngine(use_fixed=True)
    protocol = dict(source_samples=str(sample_path), source_samples_sha256=sha(sample_path),
                    seed=args.seed, data_sha256=data_hashes, split_sha256=split_hashes, class_counts=counts,
                    code_sha256=sha(__file__), engine_sha256=sha(ROOT / "Knowledge_Base/scripts/Knowledge_Engine.py"),
                    knowledge_sha256=engine.hashes, settings=engine.settings,
                    labels=list(range(6)), excluded_class=7, samples_per_direction=args.samples,
                    evaluation="label_id_clean; abstentions count as errors; no thresholds tuned",
                    scope="Target knowledge is based on existing full target data; not knowledge-held-out zero-shot transfer.",
                    modes={"engine_all": "Fixed prior first then knowledge matching; all common classes 0-5, no VTMamba candidates"})
    (args.output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    summary, predictions = [], []
    with (args.output / "evidence.jsonl").open("w", encoding="utf-8") as evidence:
        for direction in ("303to304", "304to303"):
            group = [r for r in requests if r["direction"] == direction]
            assert len(group) == args.samples and set(r["truth"] for r in group) == set(range(6))
            unit = direction.split("to")[1]
            for mode, evaluator in (("engine_all", engine),):
                results = []
                for item in group:
                    candidates = list(range(6))
                    result = evaluator.predict(item["observations"], unit, candidates)
                    pred = result["label_id"]
                    assert pred is None or pred in candidates
                    row = dict(id=item["id"], direction=direction, mode=mode, truth=item["truth"],
                               prediction=pred, state=result["state"], correct=pred == item["truth"],
                               fixed_rule=result["fixed_match"]["rule_id"] if result["fixed_match"] else "")
                    predictions.append(row); results.append(row)
                    evidence.write(json.dumps({**row, "engine": result}, ensure_ascii=False, allow_nan=False) + "\n")
                correct = sum(r["correct"] for r in results)
                accepted = sum(r["prediction"] is not None for r in results)
                f1s = []
                matrix = []
                for label in range(6):
                    tp = sum(r["truth"] == label and r["prediction"] == label for r in results)
                    fp = sum(r["truth"] != label and r["prediction"] == label for r in results)
                    fn = sum(r["truth"] == label and r["prediction"] != label for r in results)
                    f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
                    matrix.append([sum(r["truth"] == label and r["prediction"] == p for r in results) for p in [None, 0, 1, 2, 3, 4, 5]])
                metrics = dict(direction=direction, mode=mode, n=len(results), correct=correct,
                               accuracy=correct / len(results), macro_f1=sum(f1s) / 6,
                               abstained=len(results)-accepted, coverage=accepted/len(results),
                               accuracy_when_decided=correct/accepted if accepted else None,
                               fixed_rule_hits=sum(r["state"] == "fixed_rule" for r in results))
                summary.append(metrics)
                (args.output / f"confusion_{direction}_{mode}.json").write_text(json.dumps(
                    dict(true_labels=list(range(6)), predicted_labels=[None, 0, 1, 2, 3, 4, 5], counts=matrix), indent=2), encoding="utf-8")
    for name, rows in (("results", summary), ("predictions", predictions)):
        with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.output / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
