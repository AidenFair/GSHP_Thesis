"""Replay both chosen source checkpoints and independently count errors."""
import json
from train import ROOT, CACHE, MCGAT, torch, np, pd, predict, common


def replay(source, target, seed):
    out = ROOT/"Output"/f"seed_{seed}"/f"{source}to{target}"
    cfg = json.loads((out/"config.json").read_text(encoding="utf8"))
    state = torch.load(out/"best.pt", map_location="cpu", weights_only=True)
    assert state["bn1.num_batches_tracked"] == state["bn2.num_batches_tracked"]
    metrics = json.loads((out/"metrics.json").read_text())
    assert state["bn1.num_batches_tracked"].item() == ((cfg["ntrain"]+31)//32)*metrics["best_epoch"]
    model = MCGAT().cuda()
    model.load_state_dict(state)
    settings = cfg["standardizer"]
    with np.load(CACHE/target/"test.npz") as held:
        ep, truth = held["endpoint"], held["label"]
    raw = np.load(CACHE/target/"features.npy", mmap_mode="r")
    preds = []
    # Calculate quantiles by sorting and linear interpolation independently.
    for i in range(0, len(ep), 256):
        windows = raw[ep[i:i+256,None] - 29 + np.arange(30)]
        x = (np.where(np.isfinite(windows), windows, settings["median"])-settings["mean"])/settings["scale"]
        ordered = np.sort(x, axis=1)
        def q(fraction):
            k = 29 * fraction
            lower = int(k)
            return ordered[:,lower] + (k-lower)*(ordered[:,lower+1]-ordered[:,lower])
        stats = [x.mean(1),x.var(1),ordered[:,0],ordered[:,-1],
                 q(.25),q(.5),q(.75),np.sqrt((x*x).mean(1))]
        preds.extend(predict(model, torch.from_numpy(np.stack(stats,-1).astype("float32")).cuda()).cpu().tolist())
    stored = pd.read_csv(out/"predictions.csv")
    assert np.array_equal(ep,stored.endpoint) and np.array_equal(preds,stored.prediction)
    cm = np.bincount(6*truth+preds, minlength=36).reshape(6,6)
    assert np.array_equal(cm,metrics["confusion"])
    diag,rows,cols = cm.diagonal(), cm.sum(1),cm.sum(0)
    independently_calculated = dict(accuracy=diag.sum()/cm.sum(),
        macro_precision=np.mean(diag/np.maximum(cols,1)),macro_recall=np.mean(diag/rows),
        macro_f1=np.mean(2*diag/(cols+rows)),normal_far=(rows[0]-diag[0])/rows[0],
        missed_fault_rate=(cols[0]-diag[0])/rows[1:].sum())
    for name, value in independently_calculated.items():
        assert np.isclose(value,metrics[name], atol=1e-12, rtol=0)
    return dict(identical_predictions=len(ep), checkpoint_epochs=metrics["best_epoch"],
                batch_updates_at_best=int(state["bn1.num_batches_tracked"]),
                test_csv_sha256=common.sha256(out/"predictions.csv"),
                independent_metrics=independently_calculated)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    result = {s+"to"+t: replay(s,t,0) for s,t in [("303","304"),("304","303")]}
    common.save_json(ROOT/"Output"/"replay_audit.json", result)
    print(result)
