"""Replay both selected stage weights and reconcile every submitted prediction."""
import argparse
import json
import shutil
import sys

from gshp_protocol import HERE, common, evaluate, np, pd
from model import PIAECAResNet
from train import GSHP_RUNS, configure_training, data_for
from routed_inference import predict_routed
import torch


def verify(direction, seed):
    output = GSHP_RUNS / f"seed_{seed}" / direction
    config = json.loads((output/"config.json").read_text(encoding="utf-8"))
    if config["model_sha256"] != common.sha256(HERE / "model.py"):
        raise ValueError("Training and verification use different model source")
    configure_training(seed)
    thresholds = json.loads((output/"thresholds.json").read_text(encoding="utf-8"))
    data = data_for(direction, config["device"])
    x_test, endpoints = data[4], data[5]
    models = []
    artifact_hashes = {}
    for stage, n_labels in ((1, 2), (2, 5)):
        selected = output / f"stage{stage}_best.pt"
        model = PIAECAResNet(x_test.size(1), n_labels).to(x_test.device)
        model.load_state_dict(torch.load(selected, map_location=x_test.device, weights_only=True))
        models.append(model)
        artifact_hashes[selected.name] = common.sha256(selected)
        history = json.loads((output / f"stage{stage}_history.json").read_text())
        if [row["epoch"] for row in history] != list(range(1,config["epochs"]+1)):
            raise ValueError(f"Incomplete history in stage {stage}")
    stage2_batch_sizes = []
    hook = models[1].register_forward_pre_hook(lambda _, inputs: stage2_batch_sizes.append(len(inputs[0])))
    try:
        routed = predict_routed(*models, x_test, config["batch_size"], thresholds["critical_classes"],
                                [thresholds[key] for key in ("t_low","t_high","t2","t2_hard")])
    finally:
        hook.remove()
    actual = routed["prediction"]
    ran = routed["stage2_ran"]
    if sum(stage2_batch_sizes) != np.count_nonzero(ran) or not np.array_equal(
            ran, np.isfinite(routed["fault_confidence"])):
        raise ValueError("Observed second-stage calls differ from the exported routing mask")
    canonical = output / "predictions.csv"
    saved = pd.read_csv(canonical)
    if not (np.array_equal(actual, saved.prediction) and np.array_equal(endpoints, saved.endpoint)):
        raise ValueError("Checkpoint replay differs from the exported predictions")
    legacy_predictions = output / "predictions_dense.csv"
    legacy_verification = output / "verification_dense.json"
    if "stage2_ran" not in saved.columns:
        if not legacy_predictions.exists():
            shutil.copy2(canonical, legacy_predictions)
        if (output / "verification.json").exists() and not legacy_verification.exists():
            shutil.copy2(output / "verification.json", legacy_verification)
        if common.sha256(legacy_predictions) != common.sha256(canonical):
            raise ValueError("The saved dense-prediction archive differs from the original")
        temporary = output / "predictions_routed.tmp"
        pd.DataFrame(dict(endpoint=endpoints, **routed)).to_csv(temporary, index=False)
        temporary.replace(canonical)
    else:
        np.testing.assert_array_equal(saved.stage2_ran, ran)
        np.testing.assert_allclose(saved.fault_confidence, routed["fault_confidence"], atol=2e-6, equal_nan=True)
    routing_audit = dict(stage1_rows=len(actual), stage2_rows=sum(stage2_batch_sizes),
                         stage2_forward_batches=len(stage2_batch_sizes), bypassed_rows=int((~ran).sum()))
    if legacy_predictions.exists():
        legacy = pd.read_csv(legacy_predictions)
        np.testing.assert_array_equal(legacy.endpoint, endpoints)
        np.testing.assert_array_equal(legacy.prediction, actual)
        comparison = pd.DataFrame(dict(endpoint=endpoints, dense_label=legacy.prediction,
                                       routed_label=actual, stage2_ran=ran))
        comparison.to_csv(output / "routing_comparison.csv", index=False)
        routing_audit.update(label_disagreements=int((legacy.prediction != actual).sum()),
                             previous_predictions_sha256=common.sha256(legacy_predictions),
                             comparison_sha256=common.sha256(output / "routing_comparison.csv"))
    if legacy_verification.exists():
        old = json.loads(legacy_verification.read_text(encoding="utf-8"))["sha256"]
        for name in ("stage1_best.pt", "stage2_best.pt"):
            if old[name] != artifact_hashes[name]:
                raise ValueError(f"Prior validated weights changed: {name}")
        routing_audit["prior_weight_hashes_match"] = True
    metrics = evaluate(HERE / "gshp_data", direction[-3:], canonical)
    if metrics != json.loads((output/"metrics.json").read_text()):
        raise ValueError("Metrics differ from an independent recount")
    for filename in ("config.json", "thresholds.json", "predictions.csv", "metrics.json", "scaler.json"):
        artifact_hashes[filename] = common.sha256(output / filename)
    for filename in ("train.py", "gshp_protocol.py", "model.py", "verify.py", "routed_inference.py"):
        artifact_hashes[filename] = common.sha256(HERE / filename)
    common.save_json(output/"verification.json", dict(verified_predictions=len(actual), seed=seed,
                     direction=direction, replay_matches=True, metric_recount_matches=True, routing=routing_audit,
                     python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                     gpu=torch.cuda.get_device_name(0) if x_test.is_cuda else None, sha256=artifact_hashes))
    print(direction, metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--direction", choices=("303to304","304to303"), required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    verify(args.direction, args.seed)
