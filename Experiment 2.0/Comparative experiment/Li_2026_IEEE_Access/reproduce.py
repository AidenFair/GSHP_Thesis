"""Run Li et al.'s released synthetic benchmarks and replay recorded real-LLM outputs."""
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "upstream" / "code"
ARCHIVED = ORIGINAL / "experiment_outputs"
LOCAL = ROOT / "run"
RESULTS = LOCAL / "experiment_outputs"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_sources():
    # Author code writes next to its source. Isolate local results from published CSVs.
    LOCAL.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    for file in ORIGINAL.glob("*.py"):
        shutil.copy2(file, LOCAL / file.name)
    sys.path.insert(0, str(LOCAL))


def run_synthetic():
    for name in ("experiment_runner", "compute_metrics", "statistical_significance", "partial_fault_experiment"):
        with (LOCAL / (name + ".log")).open("w", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, str(LOCAL / (name + ".py"))], check=True, cwd=LOCAL,
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"},
                stdout=log, stderr=subprocess.STDOUT,
            )
    originals = {}
    for name in ("metrics.json", "comprehensive_metrics.json", "statistical_significance_summary.json"):
        originals[name] = load_json(ARCHIVED / name) == load_json(RESULTS / name)
    reference = load_csv(ARCHIVED / "predictions.csv")
    generated = load_csv(RESULTS / "predictions.csv")
    paired = list(zip(reference, generated, strict=True))
    originals["predictions.csv"] = reference == generated
    fields = ("true_fault", "expert_fault", "llm_fault", "hybrid_fault")
    originals["label_disagreements"] = {
        field: sum(a[field] != b[field] for a, b in paired) for field in fields
    }
    original_seeds = load_json(ARCHIVED / "statistical_significance_summary.json")
    local_seeds = load_json(RESULTS / "statistical_significance_summary.json")
    originals["all_ten_seed_rows"] = original_seeds["per_seed"] == local_seeds["per_seed"]
    originals["seed_summary_differences"] = {
        key: {"local": value, "published": original_seeds["summary"][key]}
        for key, value in local_seeds["summary"].items() if original_seeds["summary"][key] != value
    }
    originals["largest_confidence_difference"] = {
        key: max(abs(float(a[key]) - float(b[key])) for a, b in paired)
        for key in ("expert_conf", "hybrid_conf", "llm_confidence")
    }
    coverage = load_json(RESULTS / "metrics.json")["coverage"]
    partial = load_json(RESULTS / "partial_fault_results.json")
    return {
        "samples": load_json(RESULTS / "metrics.json")["total_samples"],
        "coverage_figure_2": {
            "draws_per_equipment_before_feasibility_filter": 2000,
            "seed": 42,
            "per_equipment_percent": coverage,
            "mean_percent": sum(coverage.values()) / len(coverage),
            "matches_archive": coverage == load_json(ARCHIVED / "metrics.json")["coverage"],
        },
        "partial_fault_table_5": {
            "seed": 42,
            "all_thresholds": partial,
            "matches_archive": partial == load_json(ARCHIVED / "partial_fault_results.json"),
        },
        "summary": load_json(RESULTS / "comprehensive_metrics.json")["overall"],
        "ten_seeds": load_json(RESULTS / "statistical_significance_summary.json")["summary"],
        "matches_released_results": originals,
    }


def replay_real_synthetic():
    from data_generator import SyntheticDataGenerator
    from real_llm_experiment import clean_fault_label
    from experiment_metrics import hybrid_decision, summarize
    from inference_engine import ProbabilisticInferenceEngine

    published = load_json(ARCHIVED / "real_llm_synthetic_metrics.json")
    config = published["configuration"]
    reference = load_csv(ARCHIVED / "real_llm_synthetic_predictions.csv")
    random.seed(config["seed"])
    generator = SyntheticDataGenerator(samples_per_eq=config["samples_per_equipment"],
                                       noise_levels=config["noise_levels"], partial_ratio=config["partial_ratio"])
    samples = [row for row in generator.generate() if row["fault"] is not None]
    random.shuffle(samples)
    samples = samples[:config["sample_size"]]
    engine = ProbabilisticInferenceEngine()
    output = []
    for sample, frozen in zip(samples, reference, strict=True):
        label = clean_fault_label(sample["fault"])
        if (sample["equipment"], label) != (frozen["equipment"], frozen["true_fault"]):
            raise ValueError("Synthetic sample alignment failed")
        predictions = engine.infer(sample["equipment"], sample["params"])
        expert, confidence = predictions[0] if predictions else (None, 0.0)
        expert = clean_fault_label(expert)
        llm = frozen["real_llm_fault"]
        hybrid, _ = hybrid_decision(expert, confidence, llm, float(frozen["real_llm_confidence"]), config["tau"])
        output.append(dict(idx=frozen["idx"], equipment=sample["equipment"], true_fault=label,
                           expert_fault=expert, real_llm_fault=llm, hybrid_fault=hybrid))
    write_csv(RESULTS / "synthetic_real_llm_replayed.csv", output)
    metrics = {key: summarize(output, key + "_fault") for key in ("expert", "real_llm", "hybrid")}
    return {"samples": len(output), "metrics": metrics, "matches_published_metrics":
            all(published[key] == value for key, value in metrics.items())}


def replay_real_public():
    from public_data_benchmark import PublicSample, summarize
    from recompute_public_llm_metrics import rebuild_records

    metrics = load_json(ARCHIVED / "public_benchmark_metrics_real_llm_kb-guided.json")
    config = Namespace(**metrics["configuration"])
    frozen = load_csv(ARCHIVED / "public_benchmark_predictions_real_llm_kb-guided.csv")
    samples = [PublicSample(source=r["source"], equipment=r["equipment"], scenario=r["scenario"],
                            params=json.loads(r["params"]), true_fault=r["true_fault"] or None,
                            start_time=r["start_time"], end_time=r["end_time"]) for r in frozen]
    # Published predicates and LLM responses are inputs. PMS and arbitration are freshly executed.
    output = rebuild_records(config, "kb-guided", frozen, samples)
    write_csv(RESULTS / "public_real_llm_replayed.csv", output)
    fields = ("expert_fault", "hybrid_fault", "arbitration_action")
    agreements = {f: sum((a[f] or "") == (b[f] or "") for a, b in zip(output, frozen)) for f in fields}
    computed = {k: summarize(output, k + "_fault") for k in ("expert", "llm", "hybrid")}
    return {"samples": len(output), "metrics": computed, "prediction_agreement_counts": agreements,
            "matches_published_metrics": all(metrics[k] == v for k, v in computed.items())}


if __name__ == "__main__":
    prepare_sources()
    summary = {"author_archive_commit": "3c2ca836a9f19b4ae3d8123463fd3afbe31cf124",
               "archive_sha256": hashlib.sha256((ROOT / "source.zip").read_bytes()).hexdigest(),
               "python": sys.version,
               "synthetic_fresh_mock": run_synthetic(),
               "synthetic_reused_real_llm": replay_real_synthetic(),
               "public_reused_predicates_and_real_llm": replay_real_public(),
               "new_llm_api_calls": 0}
    (ROOT / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
