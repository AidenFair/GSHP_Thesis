"""Run the ten fixed seeds with the frozen GSHP trainer and verify saved weights."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "Output" / "figure1_he"
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 23, 42)
DIRECTIONS = ("303to304", "304to303")
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "normal_far", "missed_fault_rate")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    frozen = read(RUNS / "protocol_freeze.json")["sha256"]
    for name in ("train.py", "model.py", "routed_inference.py", "gshp_protocol.py"):
        if sha256(ROOT / name) != frozen[name]:
            raise RuntimeError(f"Frozen trainer file changed: {name}")
    results = []
    for seed in SEEDS:
        for direction in DIRECTIONS:
            out = RUNS / f"seed_{seed}" / direction
            args = ["--direction", direction, "--seed", str(seed)]
            if not (out / "metrics.json").exists():
                print(f"Training {direction} seed={seed}", flush=True)
                subprocess.run([sys.executable, "-s", "-u", "train.py", *args], cwd=ROOT, check=True)
            if not (out / "verification.json").exists():
                subprocess.run([sys.executable, "-s", "-u", "verify.py", *args], cwd=ROOT, check=True)
            verification = read(out / "verification.json")
            report = read(out / "metrics.json")
            expected = {"303to304": 44900, "304to303": 43778}[direction]
            if not (verification["replay_matches"] and verification["metric_recount_matches"] and
                    verification["verified_predictions"] == report["samples"] == expected):
                raise ValueError(f"Invalid replay verification in {out}")
            for key in ("predictions.csv", "metrics.json", "stage1_best.pt", "stage2_best.pt"):
                if verification["sha256"][key] != sha256(out / key):
                    raise ValueError(f"{out / key} changed since verification")
            record = dict(direction=direction, seed=seed, samples=expected)
            for key in METRICS:
                value = float(report[key]) * 100
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite metric: {out}, {key}")
                record[key] = value
            results.append(record)
            print(f"Verified {direction} seed={seed}: {record['accuracy']:.2f}%", flush=True)
    summary = []
    for direction in DIRECTIONS:
        subset = [row for row in results if row["direction"] == direction]
        row = dict(direction=direction, n=len(subset))
        for key in METRICS:
            values = [r[key] for r in subset]
            row[key + "_mean_pct"] = statistics.mean(values)
            row[key + "_sd_pct"] = statistics.stdev(values)
        summary.append(row)
    for name, rows in (("ten_seed_runs.csv", results), ("ten_seed_summary.csv", summary)):
        destination = RUNS / name
        tmp = destination.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(destination)


if __name__ == "__main__":
    main()
