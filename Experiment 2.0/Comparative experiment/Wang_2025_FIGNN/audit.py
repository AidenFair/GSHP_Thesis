"""Check split membership, literal fuzzy inference, and all saved predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train import CACHE, ROOT, NCLASS, NFEAT, GROUND, AUX, Unit, FIGNN, dump, split


def digest(file):
    result=hashlib.sha256()
    with file.open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):
            result.update(block)
    return result.hexdigest()


def literal_activation(x):
    a=-1.
    return np.where(x<=.5, (-26*a/7-13/5)*x**3+(13*a/7+27/10)*x**2+3*x/10,
                    (-2*a/7-1/5)*x**3+(17*a/7+3/10)*x**2+(.9-22*a/7)*x+a)


def literal_norm(x):
    # Direct double precision translation of normalize.py (independent from
    # the canceled min-max scaling used in the batched PyTorch port).
    lo=x.min(axis=1,keepdims=True)
    hi=x.max(axis=1,keepdims=True)
    z=(x-lo+1e-8)/(hi-lo+1e-8)
    return z/np.linalg.norm(z,ord=1,axis=1,keepdims=True)


def literal_prediction(raw_window,mean,sd,state,initial_graph):
    # Numpy valid convolutions on each individual raw window independently.
    x=np.asarray(raw_window,dtype=np.float64)
    levels=np.column_stack([(np.convolve(x[:,j],np.ones(3)/3,'valid')-mean[j])/sd[j] for j in range(NFEAT)])
    rates=np.column_stack([np.convolve(np.diff(v),np.ones(3)/3,'valid') for v in levels.T])
    xb=np.column_stack((levels[2:-1],rates))[::2].T
    z=np.tanh(xb*state["ramp"].numpy())
    g=literal_activation(np.r_[z.clip(0),(-z).clip(0)])
    facts=np.vstack((g,np.full((NCLASS+AUX,g.shape[1]),1e-8)))
    weights=state["weight"].numpy()
    for _ in range(4):
        w=literal_norm(literal_norm(weights*facts.mean(axis=1))*initial_graph)
        facts=literal_activation(w@facts)
    return facts[GROUND:GROUND+6].mean(axis=1)


def reference(source, phase, variant, seed=23):
    target="304" if source=="303" else "303"
    folder=ROOT/"Output"/("FIGNN_C" if variant=="causal" else "FIGNN_K")/f"seed_{seed}"/f"{source}to{target}"
    cfg=json.loads((folder/"config.json").read_text(encoding="utf8"))
    mean=np.array(cfg["normal_mean"]); sd=np.array(cfg["normal_sd"])
    train=split(source,"train"); val=split(source,"val"); test=split(source,"test")
    raw=np.load(CACHE/source/"features.npy",mmap_mode="r")
    truth_path=ROOT.parents[1]/"Data"/f"{source}_修正版"/f"热泵{source}数据_修正版_噪声.csv"
    frame=pd.read_csv(truth_path,usecols=["label_id_clean","Timestamp"])
    frame["Timestamp"]=pd.to_datetime(frame.Timestamp)
    frame=frame.sort_values("Timestamp",kind="stable").reset_index(drop=True)
    assert np.array_equal(frame.label_id_clean.to_numpy()[train["endpoint"]],train["label"])
    normal=train["endpoint"][train["label"]==0]
    assert np.array_equal(mean,raw[normal].astype("float64").mean(0).astype("f4"))
    assert np.array_equal(sd,np.where((v:=raw[normal].astype("float64").std(0))>1e-8,v,1).astype("f4"))
    mask=(np.load(folder/"graph.npz")["access"])
    saved=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    model=FIGNN(torch.from_numpy(mask),iterations=4).cuda()
    model.load_state_dict(saved["model"])
    held=Unit(raw,mean.astype("f4"),sd.astype("f4"))
    selected=np.array([val["endpoint"][val["label"]==i][0] for i in range(6)])
    with torch.no_grad():
        actual=model(held.windows(torch.tensor(selected,device="cuda"))).cpu().numpy()
    literal=np.array([literal_prediction(raw[e-29:e+1],mean,sd,saved["model"],mask) for e in selected])
    max_err=float(abs(literal-actual).max())
    if max_err>2e-3 or not np.array_equal(literal.argmax(1),actual.argmax(1)):
        raise AssertionError((literal,actual,max_err))
    audit=dict(phase=phase,source=source,target=target,seed=seed,calibration_rows=int(len(normal)),
               source_train_only_normal_verified=True,source_window_counts={"train":len(train["endpoint"]),"val":len(val["endpoint"]),"holdout":len(test["endpoint"])},
               source_val_reference_endpoints=selected.tolist(), literal_graph_max_abs_error=max_err,
               parity_classes_match=True,best_epoch=saved["epoch"],architecture_figure="paper Fig. 3 / Fig. 4",
               code_sha256={p.name:digest(p) for p in (
                   (ROOT/"Output"/"FIGNN_C"/"train_at_launch.py" if variant=="causal" and seed==23 else ROOT/"train.py"),
                   ROOT/"causal.py",ROOT/"author.zip",ROOT/"sources"/"article.pdf")})
    if phase=="final":
        current=split(target,"test")
        pred=pd.read_csv(folder/"predictions.csv")
        assert np.array_equal(pred.endpoint,current["endpoint"]) and not pred.endpoint.duplicated().any()
        scores=pred[[f"membership_{i}" for i in range(NCLASS)]].to_numpy()
        assert np.array_equal(pred.prediction,scores.argmax(1))
        cm=np.zeros((6,6),dtype=int)
        np.add.at(cm,(current["label"],pred.prediction),1)
        precision=np.divide(cm.diagonal(),cm.sum(0),out=np.zeros(6),where=cm.sum(0)>0)
        recall=cm.diagonal()/cm.sum(1)
        f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(6),where=precision+recall>0)
        six=dict(accuracy=cm.trace()/cm.sum(),macro_precision=precision.mean(),macro_recall=recall.mean(),
                 macro_f1=f1.mean(),normal_far=cm[0,1:].sum()/cm[0].sum(),missed_fault_rate=cm[1:,0].sum()/cm[1:].sum())
        summary=json.loads((folder/"metrics.json").read_text())
        assert all(abs(summary[k]-v)<1e-10 for k,v in six.items())
        assert cm.tolist()==summary["confusion"] and cfg["epochs"]==len(json.loads((folder/"history.json").read_text()))
        accepts=pred.accepted_paper_rule.to_numpy(dtype=bool)
        audit.update(samples=len(pred),matching_metrics=six,all_test_endpoints_verified=True,
                     accepted=int(accepts.sum()),rejected=int((~accepts).sum()),coverage=float(accepts.mean()),
                     accuracy_with_rejects_scored_incorrect=float(np.mean((pred.prediction==current["label"])&accepts)),
                     confusion=cm.tolist(),prediction_sha256=digest(folder/"predictions.csv"))
    dump(folder/("audit_"+phase+".json"),audit)
    print(json.dumps(audit,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",choices=["303","304"]);p.add_argument("--phase",choices=["validation","final"],default="final")
    p.add_argument("--variant",choices=["causal","knowledge_full"],default="causal")
    p.add_argument("--seed",type=int,default=23)
    args=p.parse_args();reference(args.source,args.phase,args.variant,args.seed)
