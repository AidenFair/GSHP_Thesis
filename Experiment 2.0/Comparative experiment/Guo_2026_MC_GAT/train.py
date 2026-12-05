"""Train Fig. 4 / Algorithm 1 of Guo et al. on the frozen GSHP holdouts."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
JI = ROOT.parent / "Ji_2026_PIA_ECA_ResNet"
sys.path.insert(0, str(JI))
from gshp_protocol import common, evaluate

CACHE = JI / "gshp_data"
NODES = ["ls_load", "hs_load", "cond_pressure", "evap_pressure",
         "hs_discharge", "ls_discharge", "chw_in", "chw_out", "cdw_in", "cdw_out",
         "chw_delta", "cdw_delta", "pressure_lift", "mean_load", "load_imbalance",
         "superheat_proxy", "subcool_proxy", "running"]
EDGE_GROUPS = {
    "two-stage compressor and refrigerant path": [(3, 0), (3, 5), (0, 5), (5, 1),
        (5, 4), (1, 4), (4, 2), (2, 3)],
    "evaporator heat exchange": [(6, 7), (3, 6), (3, 7), (6, 10), (7, 10)],
    "condenser heat exchange": [(8, 9), (2, 8), (2, 9), (8, 11), (9, 11)],
    "pressure lift and compression load balance": [(2, 12), (3, 12), (0, 13),
        (1, 13), (0, 14), (1, 14), (13, 17)],
    "refrigerant state proxies": [(4, 15), (3, 15), (2, 16)],
}
STATS = ["mean", "population_variance", "minimum", "maximum", "lower_quartile",
         "median", "upper_quartile", "root_mean_square"]


def physical_graph():
    mask = torch.eye(len(NODES), dtype=torch.bool)
    for pairs in EDGE_GROUPS.values():
        for a, b in pairs:
            mask[a,b] = mask[b,a] = True
    return mask


class DenseGAT(nn.Module):
    """Additive GAT (Eq. 2-5); dense mask is shared by all window graphs."""
    def __init__(self, inputs, heads, concat):
        super().__init__()
        self.heads = heads
        self.concat = concat
        self.linear = nn.Linear(inputs, heads * 64, bias=False)
        self.left = nn.Parameter(torch.empty(1, heads, 1, 64))
        self.right = nn.Parameter(torch.empty_like(self.left))
        self.bias = nn.Parameter(torch.zeros(64 * heads if concat else 64))
        nn.init.xavier_uniform_(self.linear.weight)
        for attention in (self.left, self.right):
            nn.init.xavier_uniform_(attention[0,:,0,:])

    def forward(self, x, adj):
        b, n = x.shape[:2]
        h = self.linear(x).reshape(b, n, self.heads, 64).transpose(1,2)
        row = (h * self.left).sum(-1)
        col = (h * self.right).sum(-1)
        scores = F.leaky_relu(row.unsqueeze(-1) + col.unsqueeze(-2), .2)
        weights = scores.masked_fill(~adj, -float("inf")).softmax(-1)
        pooled = weights @ h
        result = pooled.transpose(1,2).reshape(b, n, -1) if self.concat else pooled.mean(1)
        return result + self.bias


class MCGAT(nn.Module):
    def __init__(self, adjacency=None, classes=6):
        super().__init__()
        self.register_buffer("adjacency", physical_graph() if adjacency is None else adjacency)
        self.gat1 = DenseGAT(8, 4, True)
        self.gat2 = DenseGAT(256, 4, False)
        self.bn1 = nn.BatchNorm1d(256)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(.3)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, classes))

    def stage(self, x, layer, norm):
        x = layer(x, self.adjacency).relu()
        return self.dropout(norm(x.flatten(0,1)).reshape_as(x))

    def forward(self, x):
        x = self.stage(x, self.gat1, self.bn1)
        x = self.stage(x, self.gat2, self.bn2)
        return self.head(x.mean(1))


def extract(raw, endpoints, preprocessing, window=30):
    result = np.empty((len(endpoints), raw.shape[1], 8), dtype="float32")
    median, mean, scale = preprocessing
    offsets = np.arange(1-window, 1)
    for start in range(0, len(endpoints), 2048):
        batch = raw[endpoints[start:start+2048,None] + offsets]
        clean = (np.where(np.isfinite(batch), batch, median) - mean) / scale
        quartiles = np.quantile(clean, [.25, .5, .75], axis=1)
        stats = [clean.mean(1), clean.var(1), clean.min(1), clean.max(1),
                 *quartiles, np.sqrt(np.square(clean).mean(1))]
        result[start:start+len(batch)] = np.stack(stats, -1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite node features")
    return torch.from_numpy(result).cuda()


def source_data(source):
    raw = np.load(CACHE / source / "features.npy", mmap_mode="r")
    parts = []
    for split in ("train","val"):
        with np.load(CACHE/source/f"{split}.npz") as data:
            parts.append((data["endpoint"], data["label"]))
    rows = raw[common.covered_rows(parts[0][0], len(raw))]
    clean = np.where(np.isfinite(rows), rows, np.nan).astype("float64")
    median = np.nanmedian(clean, axis=0)
    filled = np.where(np.isfinite(clean), clean, median)
    mean, scale = filled.mean(0), filled.std(0)
    scale[scale < 1e-8] = 1
    prep = [median, mean, scale]
    return [(extract(raw, ep, prep), torch.tensor(labels, device="cuda")) for ep, labels in parts], prep


def atomic_save(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


@torch.inference_mode()
def predict(model, X):
    model.eval()
    return torch.cat([model(x).argmax(1) for x in X.split(256)])


class CapturedStep:
    """Replay fixed-size batches with standard Adam updates and fresh dropout masks."""
    def __init__(self, model, opt):
        self.model = model
        self.opt = opt
        self.graph = None
        self.count = 0
        self.x = self.y = None
        self.stream = torch.cuda.Stream()

    def eager(self, x, y):
        self.opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.model(x), y)
        loss.backward()
        self.opt.step()

    def __call__(self, x, y):
        self.count += 1
        if len(x) != 32:
            self.eager(x, y)
            return
        if self.count <= 3:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                self.eager(x,y)
            torch.cuda.current_stream().wait_stream(self.stream)
            return
        if self.graph is None:
            self.x, self.y = x.clone(), y.clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.eager(self.x,self.y)
        else:
            self.x.copy_(x)
            self.y.copy_(y)
        self.graph.replay()


def run(source, target, seed, epochs, patience):
    out = ROOT / "Output" / f"seed_{seed}" / f"{source}to{target}"
    out.mkdir(parents=True, exist_ok=True)
    common.seed_everything(seed)
    (train, valid), prep = source_data(source)
    config = dict(source=source, target=target, seed=seed, epochs=epochs, patience=patience,
        window=30, batch_size=32, ntrain=len(train[0]), nval=len(valid[0]), statistics=STATS,
        node_order=NODES, fixed_edges=EDGE_GROUPS, standardizer=dict(zip(["median","mean","scale"], prep)),
        paper="10.1016/j.enbuild.2026.117450", torch=torch.__version__)
    common.save_json(out/"config.json", config)
    model = MCGAT().cuda()
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5, fused=True, capturable=True)
    latest = out/"resume.pt"
    history = []
    best, best_epoch = -1, 0
    if latest.is_file():
        state = torch.load(latest, weights_only=False, map_location="cuda")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
    step = CapturedStep(model, opt)
    x,y = train
    for epoch in range(len(history)+1, epochs+1):
        if epoch-best_epoch > patience and best_epoch:
            break
        tick = time.monotonic()
        torch.manual_seed(seed+epoch)
        model.train()
        ids = torch.randperm(len(y), device=x.device)
        for batch in ids.split(32):
            step(x[batch], y[batch])
        val = predict(model, valid[0])
        score = (val == valid[1]).float().mean().item()
        if score > best:
            best, best_epoch = score, epoch
            atomic_save(out/"best.pt", model.state_dict())
        history.append(dict(epoch=epoch, validation_accuracy=score, seconds=time.monotonic()-tick))
        atomic_save(latest, dict(model=model.state_dict(), optimizer=opt.state_dict(), history=history,
                    best=best, best_epoch=best_epoch))
        common.save_json(out/"history.json", history)
        print(source, epoch, history[-1], flush=True)
    model.load_state_dict(torch.load(out/"best.pt", weights_only=True))
    with np.load(CACHE/target/"test.npz") as held:
        endpoints = held["endpoint"]
    test = extract(np.load(CACHE/target/"features.npy", mmap_mode="r"), endpoints, prep)
    guesses = predict(model, test).cpu().numpy()
    csv = out/"predictions.csv"
    pd.DataFrame(dict(endpoint=endpoints, prediction=guesses)).to_csv(csv, index=False)
    metrics = evaluate(CACHE, target, csv)
    common.save_json(out/"metrics.json", dict(**metrics, best_epoch=best_epoch, validation_accuracy=best))
    print(source, target, metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=["303","304","both"], default="both")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    for s, t in [("303","304"),("304","303")]:
        if s == a.source or a.source == "both":
            run(s,t,a.seed,a.epochs,a.patience)
