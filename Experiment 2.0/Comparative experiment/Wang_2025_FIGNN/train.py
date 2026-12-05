"""Two-direction evaluation of the published knowledge-guided graph option of FIGNN."""
import argparse
import hashlib
import json
import math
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
CACHE = ROOT.parent / "Ji_2026_PIA_ECA_ResNet" / "gshp_data"
sys.path.insert(0, str(CACHE.parent))
from gshp_protocol import evaluate
from causal import fit_graph

EPS = 1e-8
NCLASS = 6
AUX = 19  # The authors' TE knowledge graph uses 19 intermediate conclusion nodes.
FEATURES = json.loads((CACHE / "protocol.json").read_text(encoding="utf8"))["features"]
NFEAT = len(FEATURES)
GROUND = 4 * NFEAT


def knowledge_graph():
    """Port k_ca() block assembly, replacing its two TE-only spreadsheets."""
    # Tuples give (receiving variable, premise variable, sign), from the
    # definitions of the measured/derived fields. Other pairs are left unknown.
    signed = [(10,6,1),(10,7,-1),(11,9,1),(11,8,-1),(12,2,1),(12,3,-1),
              (13,0,1),(13,1,1),(17,13,1),(15,4,1),(15,3,-1),(16,2,1)]
    prior = np.eye(NFEAT)
    for to_node, from_node, sign in signed:
        prior[to_node, from_node] = sign
    prior = np.tile(prior, (2, 2))
    pos, neg = (prior == 1), (prior == -1)
    # 2 = either direction can be an indirect sign. No empirical fault thresholds.
    # Conservative proxy relationships: vane → loading; oil pump → low stage
    # loading/trip; high current → high-stage load; high discharge pressure →
    # condenser-side pressure; high bypass differential → water-side symptoms.
    # Compressor outlet pressure and bypass differential are not measured directly.
    symptoms = {
        1: {0:2,1:2,13:2,14:2,17:2},
        2: {0:2,5:2,13:2,17:2},
        3: {1:1,4:2,13:2,14:2,17:2},
        4: {2:1,4:2,12:2,16:2},
        5: {6:2,7:2,8:2,9:2,10:2,11:2},
    }
    symptom_matrix = np.zeros((NCLASS - 1, 2*NFEAT), dtype=int)
    for label, channels in symptoms.items():
        for channel, sign in channels.items():
            symptom_matrix[label-1, channel] = sign
            symptom_matrix[label-1, channel+NFEAT] = 2
    sy_pos = np.isin(symptom_matrix, (1, 2))
    sy_neg = np.isin(symptom_matrix, (-1, 2))
    class_edges = np.vstack((np.ones((1,GROUND)), np.hstack((sy_pos,sy_neg)), np.ones((AUX,GROUND))))
    conclusions = NCLASS + AUX
    adjacent = np.zeros((GROUND + conclusions, GROUND + conclusions), dtype=np.float32)
    adjacent[:GROUND,:GROUND] = np.block([[pos,neg],[neg,pos]])
    adjacent[GROUND:,:GROUND] = class_edges
    adjacent[GROUND:GROUND+NCLASS,GROUND:GROUND+NCLASS] = np.eye(NCLASS)
    adjacent[GROUND+NCLASS:,GROUND+NCLASS:] = 1
    return torch.tensor(adjacent), dict(features=FEATURES, signed_edges=signed, symptoms=symptoms)


def activation(x):
    # Equations (16), (17) with a = -1; Horner form.
    left = (((26/7 - 13/5)*x + (27/10-13/7))*x + 0.3)*x
    right = (((2/7 - 1/5)*x + (3/10-17/7))*x + (0.9+22/7))*x - 1
    return torch.where(x <= 0.5, left, right)


def normalize_rows(x):
    # Authors' min-max scaling followed by L1 normalization. The intermediate
    # positive (max-min+eps) divides every element of a row and cancels exactly.
    shifted = x - x.amin(-1, keepdim=True) + EPS
    return shifted / shifted.sum(-1, keepdim=True)


class FIGNN(nn.Module):
    def __init__(self, graph, initial=None, iterations=2):
        super().__init__()
        self.iterations=iterations
        self.register_buffer("mask", graph)
        self.ramp = nn.Parameter(torch.full((2*NFEAT, 1), 1e-3))
        self.weight = nn.Parameter(graph + torch.empty_like(graph).uniform_(-0.4,0.4) if initial is None else initial.clone())

    def forward(self, window):
        signed = (window * self.ramp).tanh()
        grounded = activation(torch.cat((signed.clamp_min(0), (-signed).clamp_min(0)), dim=1))
        states = torch.cat((grounded, grounded.new_full((len(window),NCLASS+AUX,window.shape[-1]), EPS)), dim=1)
        # Shared graph layer; only class rows of the final update feed the loss.
        for indices in (slice(None),)*(self.iterations-1) + (slice(GROUND,GROUND+NCLASS),):
            score = self.weight[indices].unsqueeze(0) * states.mean(-1).unsqueeze(1)
            edges = normalize_rows(normalize_rows(score) * self.mask[indices])
            states = activation(torch.bmm(edges, states))
        return states.mean(-1)


def source_stats(raw, train, endpoint_only=True):
    endpoints = train["endpoint"][train["label"] == 0]
    if endpoint_only:
        rows=raw[endpoints].astype(np.float64)
        return rows.mean(0).astype("f4"), np.where(rows.std(0)>1e-8,rows.std(0),1).astype("f4")
    diff = np.zeros(len(raw)+1,dtype=np.int32)
    np.add.at(diff,endpoints-29,1)
    np.add.at(diff,endpoints+1,-1)
    rows = raw[np.cumsum(diff[:-1]) > 0].astype(np.float64)
    mean, sd = rows.mean(0), rows.std(0)
    return mean.astype("f4"), np.where(sd > 1e-8, sd, 1).astype("f4")


class Unit:
    def __init__(self, raw, mean, sd):
        # Causal smoothing is precomputed once and then sliced so that every
        # retained value uses only the 30 raw rows of the indexed window.
        z = (torch.from_numpy(raw.copy()).cuda() - torch.tensor(mean,device="cuda")) / torch.tensor(sd,device="cuda")
        smooth = (z[2:]+z[1:-1]+z[:-2])/3
        delta = smooth[1:]-smooth[:-1]
        self.history = torch.cat((smooth[2:-1], (delta[2:]+delta[1:-1]+delta[:-2])/3),dim=1)
        self.offsets = torch.arange(0,25,2,device="cuda")

    def windows(self, endpoints):
        return self.history[endpoints[:,None]-29+self.offsets].transpose(1,2)


def split(unit, name):
    with np.load(CACHE/unit/(name+".npz")) as data:
        return {k: data[k] for k in data.files}


def accuracy(model, unit, ep, labels, batch):
    with torch.no_grad():
        scores = torch.cat([model(unit.windows(ix)) for ix in ep.split(batch)])
        if not torch.isfinite(scores).all():
            raise ArithmeticError("A non-finite FIGNN score was produced")
        return (scores.argmax(1)==labels).float().mean().item()


def dump(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    os.replace(pending,path)


def save_model(path,state):
    pending = path.with_suffix(".tmp")
    torch.save(state,pending)
    os.replace(pending,path)


def run(source, args):
    target = "304" if source=="303" else "303"
    output=ROOT/"Output"
    if args.variant!="knowledge":
        output=output/("FIGNN_C" if args.variant=="causal" else "FIGNN_K")
    folder = output / f"seed_{args.seed}" / f"{source}to{target}"
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tr, val = split(source,"train"), split(source,"val")
    ep, labels, ve, vl = [torch.tensor(array,dtype=torch.long,device="cuda")
                          for array in (tr["endpoint"],tr["label"],val["endpoint"],val["label"])]
    raw = np.load(CACHE/source/"features.npy",mmap_mode="r")
    mean,sd = source_stats(raw,tr,endpoint_only=args.variant!="knowledge")
    if args.variant=="causal":
        mask,init,rules=fit_graph(raw,tr,mean,sd)
        graph=torch.from_numpy(mask)
        np.savez_compressed(folder/"graph.npz",access=mask,initial_weights=init)
        model=FIGNN(graph,torch.from_numpy(init),4).cuda()
    else:
        graph, rules = knowledge_graph()
        model = FIGNN(graph,iterations=2 if args.variant=="knowledge" else 4).cuda()
        np.savez_compressed(folder/"graph.npz",access=graph.numpy(),initial_weights=model.weight.detach().cpu().numpy())
    opt = torch.optim.Adam(model.parameters(),lr=0.05,eps=1e-7)
    source_unit = Unit(raw,mean,sd)
    config = dict(direction=f"{source}to{target}",seed=args.seed,batch=args.batch,epochs=args.epochs,
                  method="FIGNN-C, causal pruning" if args.variant=="causal" else "FIGNN knowledge-based, author k_ca/kca_w",
                  iterations=model.iterations, input_window=30,
                  ground_nodes=GROUND, intermediate_nodes=AUX, class_nodes=NCLASS, graph_density=graph.mean().item(),
                  training_windows=len(ep), validations=len(ve), steps_per_epoch=math.ceil(len(ep)/args.batch),
                  learning_rate=0.05, normal_mean=mean.tolist(),normal_sd=sd.tolist(),prior=rules,
                  published_comparator="300 epochs; Adam 0.05; batch 16; average filter=3; TE class nodes=21, aux=19",
                  gpu=torch.cuda.get_device_name())
    dump(folder/"config.json",config)
    ckpt=folder/"checkpoint.pt"
    start,best,logs=0,-1,[]
    if ckpt.exists():
        saved=torch.load(ckpt,map_location="cpu",weights_only=True)
        if saved["config"]!=config:
            raise ValueError("The saved configuration differs")
        start,best,logs=saved["epoch"],saved["best"],saved["history"]
        model.load_state_dict(saved["model"]); opt.load_state_dict(saved["optimizer"])
    captured = None
    if getattr(args, "capture_gradients", False):
        from graph_step import FixedBatchGradients
        captured = FixedBatchGradients(model,opt,args.batch)
    timer=time.monotonic()
    for epoch in range(start+1,args.epochs+1):
        epoch_timer=time.monotonic()
        order=torch.randperm(len(ep),generator=torch.Generator().manual_seed(args.seed+epoch)).cuda()
        epoch_loss=torch.zeros((),device="cuda")
        for ix in order.split(args.batch):
            if captured:
                loss=captured(source_unit.windows(ep[ix]),labels[ix])
            else:
                opt.zero_grad(set_to_none=True)
                scores=model(source_unit.windows(ep[ix]))
                loss=F.cross_entropy(scores,labels[ix])
                loss.backward()
                model.ramp.grad.mul_(0.25)
                opt.step()
            epoch_loss+=loss.detach()*len(ix)
        acc=accuracy(model,source_unit,ve,vl,args.batch)
        loss_value=float(epoch_loss/len(ep))
        if not math.isfinite(loss_value):
            raise ArithmeticError("Non-finite training loss")
        logs.append(dict(epoch=epoch,loss=loss_value,val_accuracy=acc,seconds=round(time.monotonic()-epoch_timer,2)))
        if acc>best:
            save_model(folder/"best.pt",dict(model=model.state_dict(),epoch=epoch,val_accuracy=acc));best=acc
        save_model(ckpt,dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,best=best,history=logs))
        dump(folder/"history.json",logs)
        print(source,epoch,logs[-1],f"elapsed={time.monotonic()-timer:.0f}s",flush=True)
    # The final held-out labels are first opened for scoring after prediction.
    test_source = CACHE/target/"test.npz"
    with np.load(test_source) as z:
        ends=z["endpoint"]
    held=Unit(np.load(CACHE/target/"features.npy",mmap_mode="r"),mean,sd)
    winner=torch.load(folder/"best.pt",map_location="cuda",weights_only=True)
    model.load_state_dict(winner["model"])
    with torch.no_grad():
        outputs=torch.cat([model(held.windows(ix)) for ix in torch.tensor(ends,device="cuda").split(args.batch)])
    if not torch.isfinite(outputs).all():
        raise ArithmeticError("Non-finite test score")
    out=outputs.cpu().numpy()
    frame=pd.DataFrame(dict(endpoint=ends,prediction=out.argmax(1),max_membership=out.max(1),
                            accepted_paper_rule=out.max(1)>0.5))
    for col in range(NCLASS):
        frame[f"membership_{col}"]=out[:,col]
    frame.to_csv(folder/"predictions.csv",index=False)
    report=evaluate(CACHE,target,folder/"predictions.csv")
    report.update(selected_epoch=winner["epoch"],completed_epochs=args.epochs,training_windows=len(ep),
                  accepted_paper_rule=int(frame.accepted_paper_rule.sum()), output_csv_sha256=hashlib.sha256((folder/"predictions.csv").read_bytes()).hexdigest())
    dump(folder/"metrics.json",report)
    print(source,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=["303","304","both"],default="both")
    p.add_argument("--batch",type=int,default=512)
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--seed",type=int,default=23)
    p.add_argument("--variant",choices=["causal","knowledge_full","knowledge"],default="causal")
    args=p.parse_args()
    torch.set_num_threads(3)
    for src in ("303","304") if args.source=="both" else (args.source,):
        run(src,args)
