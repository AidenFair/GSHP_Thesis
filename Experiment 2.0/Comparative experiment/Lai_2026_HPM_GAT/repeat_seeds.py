"""Resume and verify both directions for the ten preselected HPM-GAT seeds."""
import argparse
import csv
import hashlib
import json
import numpy as np
import pandas as pd
import torch

from train import HERE, DIMS, HPMGAT, nodes, one_direction, prepare, snapshot_rows, subset
from verify_results import audit


SEEDS = (0,1,2,3,4,5,6,7,23,42)
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "normal_far", "missed_fault_rate")


def write_table(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def replay():
    """Rebuild the target input and rerun each saved validation-selected checkpoint."""
    records = []
    torch.set_float32_matmul_precision("high")
    for src, target in (("303","304"), ("304","303")):
        endpoints, truth = subset(target, "test")
        raw = snapshot_rows(target)
        for seed in SEEDS:
            run = HERE / "runs" / f"{src}to{target}_s{seed}_b1024"
            model = HPMGAT(DIMS,6).cuda().eval()
            weight_path = run / "best.pt"
            best = torch.load(weight_path, map_location="cuda", weights_only=True)
            model.load_state_dict(best["model"])
            x = prepare(raw,endpoints,best["mean"].cpu().numpy(),best["std"].cpu().numpy(),"cuda")
            predictions, supports = [], []
            with torch.inference_mode():
                for z in x.split(1024):
                    out = model(nodes(z))
                    predictions.append(out["logits"].argmax(1))
                    supports.append(out["graph_edges"] > 0)
            result = torch.cat(predictions).cpu().numpy()
            support = torch.cat(supports).cpu().numpy()
            submitted = pd.read_csv(run / "target_predictions.csv")
            np.testing.assert_array_equal(submitted.endpoint, endpoints)
            mismatched = submitted.prediction.to_numpy() != result
            with np.load(run / "target_interpretation.npz") as interp:
                support_changed = np.any(support != (interp["adjacency"] > 0), axis=(1,2))
            metrics, epoch = audit(src,target,seed)
            assert best["epoch"] == epoch
            cm = np.bincount(6*truth + result, minlength=36).reshape(6,6)
            hits = cm.diagonal()
            actual, predicted = cm.sum(1), cm.sum(0)
            audited_rates = dict(accuracy=hits.sum()/cm.sum(), macro_precision=(hits/predicted.clip(min=1)).mean(),
                                 macro_recall=(hits/actual).mean(), macro_f1=(2*hits/(actual+predicted)).mean(),
                                 normal_far=cm[0,1:].sum()/actual[0], missed_fault_rate=cm[1:,0].sum()/actual[1:].sum())
            last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
            expected_steps = 50 * ((metrics["train_windows"] + 1023) // 1024)
            for state in last["optimizer"]["state"].values():
                assert int(state["step"]) == expected_steps
            records.append(dict(source=src,target=target,seed=seed,windows=len(x),
                                best_source_epoch=int(epoch),adamw_steps=expected_steps,
                                mismatched_predictions=int(mismatched.sum()),
                                changed_support=int(support_changed.sum()),
                                disagreements_with_changed_support=int((mismatched & support_changed).sum()),
                                maximum_accuracy_difference_pp=100*mismatched.mean(),
                                replay_predictions_sha256=hashlib.sha256(result.tobytes()).hexdigest(),
                                actual_metric_difference_pp={k:100*(v-metrics[k]) for k,v in audited_rates.items()},
                                all_formal_metrics_verified=True,
                                weights_sha256=hashlib.sha256(weight_path.read_bytes()).hexdigest()))
    path = HERE / "runs" / "ten_seeds" / "replay.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(records,indent=2), encoding="utf-8")
    pending.replace(path)
    if any(row["mismatched_predictions"] for row in records):
        raise AssertionError(f"Changing predictions when replaying saved weights: inspect {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-capture", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Verify all ten completed seeds from saved weights")
    options = parser.parse_args()
    torch.set_num_threads(2)
    if options.replay:
        replay()
        return
    rows = []
    output = HERE / "runs" / "ten_seeds"
    output.mkdir(exist_ok=True)
    for seed in (42, *SEEDS[:-1]):
        for src, tgt in (("303","304"),("304","303")):
            folder = HERE / "runs" / f"{src}to{tgt}_s{seed}_b1024"
            if not (folder / "metrics.json").is_file():
                args = argparse.Namespace(seed=seed, epochs=50, device="cuda", batch=1024,
                                          capture=not options.no_capture)
                print(f"TRAIN seed={seed} direction={src}to{tgt}", flush=True)
                one_direction(args, src, tgt)
            metrics, epoch = audit(src, tgt, seed)
            rows.append(dict(source=src, target=tgt, seed=seed, best_epoch=int(epoch),
                             **{key: metrics[key] for key in METRICS}))
            write_table(output / "results.csv", rows)
            print(f"VERIFIED seed={seed} direction={src}to{tgt}", flush=True)
    mean_rows = []
    for unit in ("303","304"):
        part = [row for row in rows if row["source"] == unit]
        assert sorted(row["seed"] for row in part) == list(SEEDS)
        for key in METRICS:
            values = [row[key] * 100 for row in part]
            mean_rows.append(dict(source=unit,target=part[0]["target"],metric=key,
                                  mean_pct=np.mean(values),sample_sd_pct=np.std(values, ddof=1)))
    write_table(output / "summary.csv", mean_rows)


if __name__ == "__main__":
    main()
