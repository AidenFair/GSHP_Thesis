"""Resume the paired ten-seed FIGNN-C evaluation using the frozen training setup."""
import argparse
import csv
import gc
import json
import msvcrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import audit
from train import CACHE, ROOT, Unit, FIGNN, dump, run


SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 23, 42)
SOURCES = ("303", "304")
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1",
           "normal_far", "missed_fault_rate")
BASE = ROOT / "Output" / "FIGNN_C"
REPORT = BASE / "ten_seeds"


def folder_for(source, seed):
    target = "304" if source == "303" else "303"
    return BASE / f"seed_{seed}" / f"{source}to{target}"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.inference_mode()
def replay(folder, seed):
    """Regenerate all endpoint predictions from the saved source-validation winner."""
    config = load(folder / "config.json")
    source, target = config["direction"].split("to")
    original = load(folder_for(source, 23) / "config.json")
    for key in original:
        if key != "seed" and config[key] != original[key]:
            raise ValueError(f"Seed {seed} changed configuration key {key}")
    if config["seed"] != seed or len(load(folder / "history.json")) != 300:
        raise ValueError("Unexpected seed or incomplete training")
    with np.load(folder / "graph.npz") as graph, np.load(folder_for(source, 23) / "graph.npz") as reference:
        for name in graph.files:
            if not np.array_equal(reference[name], graph[name]):
                raise ValueError(f"Source-only graph mismatch for {name}")
        model = FIGNN(torch.from_numpy(graph["access"]), iterations=4).cuda().eval()
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cuda", weights_only=True)["model"])
    with np.load(CACHE / target / "test.npz") as data:
        ends = data["endpoint"]
    unit = Unit(np.load(CACHE / target / "features.npy", mmap_mode="r"),
                np.array(config["normal_mean"],dtype="f4"), np.array(config["normal_sd"],dtype="f4"))
    predictions = pd.read_csv(folder / "predictions.csv")
    if not np.array_equal(predictions.endpoint, ends):
        raise ValueError("Holdout endpoint mismatch")
    maximum_error = 0.
    for offset in range(0, len(ends), config["batch"]):
        block = ends[offset:offset+config["batch"]]
        scores = model(unit.windows(torch.as_tensor(block, device="cuda"))).cpu().numpy()
        saved = predictions.iloc[offset:offset+len(block)]
        if not np.array_equal(scores.argmax(1), saved.prediction):
            raise ValueError("Replayed prediction mismatch")
        expected = saved[[f"membership_{i}" for i in range(6)]].to_numpy()
        maximum_error = max(maximum_error, float(np.abs(scores-expected).max()))
    if maximum_error > 1e-5:
        raise ValueError(f"Replayed membership values differ: {maximum_error}")
    return {"seed":seed, "direction":config["direction"], "matched_endpoints":len(ends),
            "maximum_membership_error":maximum_error,
            "predictions_sha256":audit.digest(folder/"predictions.csv")}


def summarize():
    records = []
    for source in SOURCES:
        for seed in SEEDS:
            folder = folder_for(source, seed)
            verified = REPORT / f"replay_{folder.name}_{seed}.json"
            if not verified.exists():
                continue
            metric = load(folder / "metrics.json")
            records.append(dict(direction=folder.name,seed=seed,samples=metric["samples"],
                                **{k:metric[k] for k in METRICS}))
    if records:
        temporary = REPORT / "per_seed.csv.tmp"
        with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(REPORT / "per_seed.csv")
    if len(records) == len(SOURCES)*len(SEEDS):
        result = {}
        for source in SOURCES:
            rows = [x for x in records if x["direction"].startswith(source)]
            result[rows[0]["direction"]] = {k:dict(mean=float(np.mean([x[k] for x in rows])),
                sd=float(np.std([x[k] for x in rows], ddof=1))) for k in METRICS}
        dump(REPORT/"aggregate.json",dict(seeds=SEEDS,aggregation="arithmetic mean and sample SD, fractions",results=result))


def execute():
    REPORT.mkdir(exist_ok=True)
    with (REPORT/"worker.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for seed in (23, *(s for s in SEEDS if s != 23)):
            for source in SOURCES:
                folder = folder_for(source,seed)
                verified = REPORT / f"replay_{folder.name}_{seed}.json"
                if verified.exists() and audit.digest(folder/"predictions.csv")==load(verified)["predictions_sha256"]:
                    continue
                if not (folder/"metrics.json").exists():
                    print(f"START training {folder.name} seed {seed}",flush=True)
                    run(source,SimpleNamespace(variant="causal",seed=seed,batch=512,epochs=300,capture_gradients=True))
                if seed!=23 or not (folder/"audit_final.json").exists():
                    audit.reference(source,"final","causal",seed)
                dump(verified,replay(folder,seed))
                summarize()
                gc.collect()
                torch.cuda.empty_cache()
        summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.summarize:
        summarize()
    else:
        execute()
