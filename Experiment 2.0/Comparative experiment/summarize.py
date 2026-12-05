"""Summarize completed runs; smoke tests are excluded by default."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("TCDF_CAN", "AWA_Ensemble", "Graph_UDA", "TCA_SVM_AD", "HDS_DANN")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", help="Omit to select the latest completed non-smoke run per method/direction")
    p.add_argument("--include-smoke", action="store_true")
    args = p.parse_args()
    rows = []
    for method in METHODS:
        for direction in ("303to304", "304to303"):
            paths = sorted((ROOT / method / "Output").glob(f"{args.run_name or '*'}/{direction}/metrics.json"),
                           key=lambda f: f.stat().st_mtime, reverse=True)
            for path in paths:
                r = json.loads(path.read_text(encoding="utf-8"))
                if r.get("smoke") and not args.include_smoke: continue
                rows.append(dict(method=method, direction=direction, accuracy=r["accuracy"],
                                 macro_f1=r["macro_f1"], samples=r["samples"],
                                 fit_and_predict_seconds=r["fit_and_predict_seconds"], smoke=r["smoke"],
                                 fidelity=r.get("fidelity", "framework_adaptation_pending_fulltext" if method in
                                                ("AWA_Ensemble", "HDS_DANN") else "verified_method_with_documented_GSHP_adaptations"),
                                 run=path.parent.parent.name, metrics_path=str(path)))
                break
    if not rows:
        print("No completed formal runs. Smoke tests are not experiment results.")
    else:
        output = ROOT / ("smoke_summary.csv" if args.include_smoke else "results_summary.csv")
        with output.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        print("method | direction | accuracy | macro-F1 | samples | smoke | fidelity")
        for r in rows:
            print(f"{r['method']} | {r['direction']} | {r['accuracy']:.2%} | {r['macro_f1']:.4f} | {r['samples']} | {r['smoke']} | {r['fidelity']}")
        print(output)
