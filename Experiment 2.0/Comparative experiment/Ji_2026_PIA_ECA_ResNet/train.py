"""Train both stages on source endpoints; calibrate on source validation only."""
import argparse
from pathlib import Path
import time
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from gshp_protocol import HERE, common, evaluate, np, pd
import torch
from torch import nn
from model import PIAECAResNet
from routed_inference import decide, infer, predict_routed

GSHP_RUNS = HERE / 'Output' / 'figure1_he'


def configure_training(seed):
    common.seed_everything(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False


def data_for(direction, device):
    src, dst = direction.split("to")
    cache = HERE / "gshp_data"
    def extract(unit, split):
        with np.load(cache / unit / f"{split}.npz") as d:
            ep, y = d["endpoint"], d["label"]
        return np.load(cache / unit / "features.npy", mmap_mode="r")[ep], y, ep
    x, y, _ = extract(src, "train")
    v, vy, _ = extract(src, "val")
    with np.load(cache / dst / "test.npz") as d:
        ep = d["endpoint"]
    t = np.load(cache / dst / "features.npy", mmap_mode="r")[ep]
    median = np.nanmedian(x, axis=0)
    filled = np.where(np.isfinite(x), x, median).astype("float64")
    mean, std = filled.mean(0), filled.std(0)
    std[std < 1e-8] = 1.0
    def zscale(values):
        raw = np.where(np.isfinite(values), values, median)
        return torch.from_numpy(np.ascontiguousarray((raw - mean) / std, dtype="float32")).to(device)
    return (zscale(x), torch.tensor(y, device=device), zscale(v), torch.tensor(vy, device=device),
            zscale(t), ep, dict(medians=median, mean=mean, std=std))


def balanced_accuracy(y, pred, k):
    cm = torch.bincount(y*k + pred, minlength=k*k).reshape(k, k)
    return (cm.diag() / cm.sum(1).clamp_min(1)).mean().item()


def save_weights(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    for attempt in range(30):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(min(.2*(attempt+1),2))


def train_stage(stage, x, y, vx, vy, hard, args, out):
    classes = int(y.max().item()) + 1
    if stage == 2:
        x, y = x[y != 0], y[y != 0] - 1
        vx, vy = vx[vy != 0], vy[vy != 0] - 1
    k = {0: classes, 1: 2, 2: classes - 1}[stage]
    target = (y != 0).long() if stage == 1 else y
    val_target = (vy != 0).long() if stage == 1 else vy
    torch.manual_seed(args.seed+1000*stage)
    model = PIAECAResNet(x.size(1), k).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=3)
    check = out / f"stage{stage}_resume.pt"
    best_path = out / f"stage{stage}_best.pt"
    best, first, history = -1., 1, []
    if check.exists():
        state = torch.load(check, map_location=x.device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        first, best, history = state["epoch"] + 1, state["best"], state["history"]
    full = torch.arange(len(x), device=x.device)
    original_weighted=stage==1 and args.direction.startswith('RP1043')
    if original_weighted:
        # Section 2.3 calls for replacement sampling, emphasizing abnormal
        # windows and the critical categories. Equal binary-class mass and a
        # 2x inner weight for RL/RO are explicit reconstruction settings.
        weights=torch.ones(len(y),device=x.device)
        weights[torch.isin(y,hard)]=2.
        weights[y==0]/=weights[y==0].sum()
        weights[y!=0]/=weights[y!=0].sum()
    elif stage == 1:
        # Start every pass with all source windows. Add replacement draws to
        # balance the two classes; emphasize scarce faults in the additional draws.
        n_good = int((y == 0).sum())
        n_bad = len(y)-n_good
        minority = full[y == 0] if n_good < n_bad else full[y != 0]
        critical = full[torch.isin(y, hard)]
        hard_extra = min(len(critical), len(y) // 10)
    for epoch in range(first, args.epochs+1):
        torch.manual_seed(args.seed + epoch + 1000 * stage)
        model.train()
        ids = full
        if original_weighted:
            ids=torch.multinomial(weights,len(y),replacement=True)
        elif stage == 1:
            extra = minority[torch.randint(len(minority), (abs(n_bad-n_good),), device=x.device)]
            bonus = critical[torch.randint(len(critical), (hard_extra,), device=x.device)]
            ids = torch.cat([full, extra, bonus])
        ids = ids[torch.randperm(len(ids), device=x.device)]
        loss_total = torch.zeros((), device=x.device)
        for indices in ids.split(args.batch_size):
            if len(indices) == 1:
                indices = torch.cat((indices, ids[:1]))
            xb, yb = x[indices], target[indices]
            if stage in (1, 2):
                fault = (yb != 0)[:, None] if stage == 1 else torch.ones_like(yb[:, None], dtype=torch.bool)
                xb = torch.where(fault, (xb * (1 + .02 * torch.randn_like(xb)) + .02 * torch.randn_like(xb))
                                 * (torch.rand_like(xb) >= .02), xb)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            loss_total += loss.detach() * len(indices)
        scores = infer(model, vx, args.batch_size)
        val = balanced_accuracy(val_target, scores.argmax(-1), k)
        sched.step(val)
        history.append(dict(epoch=epoch, loss=float(loss_total/len(ids)), val_balanced_accuracy=val))
        if val > best:
            best = val
            save_weights(best_path, model.state_dict())
        save_weights(check, dict(epoch=epoch, best=best, model=model.state_dict(), scheduler=sched.state_dict(),
                                 optimizer=opt.state_dict(), history=history))
        common.save_json(out/f"stage{stage}_history.json", history)
        print(f"{args.direction} stage {stage} epoch {epoch}/{args.epochs} val={val:.5f}", flush=True)
    model.load_state_dict(torch.load(best_path, map_location=x.device, weights_only=True))
    return model.eval()


def calibrate(abn, probs, y, hard):
    classes = probs.shape[1] + 1
    conf, pred = probs.max(1), probs.argmax(1) + 1
    # Add score quantiles on healthy validation samples to resolve saturated scores.
    cutoffs = np.unique(np.r_[[.025,.10,.25,.5,.75,.90,.975,1.0],
                               np.quantile(abn[y == 0], [.5,.75,.90,.95,.975,.99])])
    best_key, best = None, None
    for low in cutoffs:
        for high in cutoffs[cutoffs >= low]:
            for accept in (.35,.50,.65,.80,.95):
                for relaxed in (.30, accept):
                    thresholds = (low, high, accept, relaxed)
                    p = decide(abn, conf, pred, hard, thresholds)
                    cm = np.bincount(classes*y+p, minlength=classes**2).reshape(classes, classes)
                    recall = cm.diagonal() / np.maximum(1, cm.sum(1))
                    key = (recall[0] >= .95, min(recall[0], .95), recall[hard].mean(), recall.mean())
                    if best_key is None or key > best_key:
                        best_key, best = key, thresholds
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=("303to304","304to303"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = GSHP_RUNS / f"seed_{args.seed}" / args.direction
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise FileExistsError("Completed run exists")
    cfg_file = out / "config.json"
    import json
    run_config = dict(vars(args), eca_kernel_sizes=[3, 5, 5, 7], precision="float32",
                      initialization="He; identity PIA coupling",
                      model_sha256=common.sha256(HERE / "model.py"))
    if cfg_file.exists() and json.loads(cfg_file.read_text(encoding="utf-8")) != run_config:
        raise ValueError("Cannot resume with changed training configuration")
    common.save_json(cfg_file, run_config)
    configure_training(args.seed)
    torch.set_num_threads(3)
    x, y, vx, vy, tx, endpoint, scaler = data_for(args.direction, args.device)
    common.save_json(out / "scaler.json", scaler)
    hard = y.bincount(minlength=6)[1:].argsort()[:2] + 1
    binary = train_stage(1, x, y, vx, vy, hard, args, out)
    mult = train_stage(2, x, y, vx, vy, hard, args, out)
    vbin = infer(binary, vx, args.batch_size)[:, 1].cpu().numpy()
    vmult = infer(mult, vx, args.batch_size).cpu().numpy()
    critical = hard.cpu().numpy()
    thresholds = calibrate(vbin, vmult, vy.cpu().numpy(), critical)
    common.save_json(out / "thresholds.json", dict(t_low=thresholds[0], t_high=thresholds[1], t2=thresholds[2],
                     t2_hard=thresholds[3], critical_classes=critical, calibration="source validation"))
    result = predict_routed(binary, mult, tx, args.batch_size, critical, thresholds)
    dest = out/"predictions.csv"
    pd.DataFrame(dict(endpoint=endpoint, **result)).to_csv(dest, index=False)
    metrics = evaluate(HERE/"gshp_data", args.direction[-3:], dest)
    common.save_json(out/"metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
