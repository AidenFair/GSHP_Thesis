"""RP-1043 benchmark using table 3 counts, table S3 parameters and figure 1."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from train import common, np, pd, torch, train_stage, infer, calibrate, configure_training
from gshp_protocol import HERE
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# The workbook preparation catalogues files in equipment-family order. Convert
# that source index to the exact eight output IDs defined in Ji Table 1.
PAPER_CODE=np.array([0,3,4,2,6,7,1,5],dtype=np.int64)
PAPER_NAMES=['normal','CF','EO','RCW','REW','NC','RL','RO']


def groupsplit(z, seed):
    """Reserve distinct time blocks in every measured condition and severity."""
    y, group, severity = (z[k] for k in ("y", "group", "severity"))
    df = pd.DataFrame(dict(y=y, group=group, severity=severity, file=z["file_id"], minute=z["row"]//6),dtype='int64')
    # A time block belongs to just one partition. If a condition changes inside
    # that minute, exclude the boundary block instead of placing it twice.
    df = df.loc[df.groupby(["file","minute"]).group.transform("nunique").eq(1)]
    keys = ["y","group","severity","file","minute"]
    blocks = df[keys].drop_duplicates()
    split = np.full(len(y), -1, np.int8)
    rng = np.random.default_rng(seed)
    parts = []
    for _, stratum in blocks.groupby(["y","group","severity"], sort=True):
        n = len(stratum)
        order = rng.permutation(n)
        a = int(n*.60)
        b = int(n*.80)
        labels = np.zeros(n,dtype=np.int8)
        labels[order[a:b]] = 1
        labels[order[b:]] = 2
        parts.append(stratum.assign(split=labels))
    tagged = df.reset_index().merge(pd.concat(parts), on=keys, validate="many_to_one")
    split[tagged["index"]] = tagged.split
    return split


def sample(ids, group, required, rng):
    """Draw near-equal counts per operating condition, using no duplicates."""
    if len(ids) < required:
        raise ValueError(f"Only {len(ids)} qualified rows for required {required}")
    groups = np.unique(group[ids])
    if len(groups) != 27:
        raise ValueError(f"Only {len(groups)} conditions exist in eligible split")
    pools = [rng.permutation(ids[group[ids] == g]) for g in rng.permutation(groups)]
    count = np.zeros(len(pools), dtype=int)
    capacities = np.array([len(p) for p in pools])
    remaining = required
    while remaining:
        available = np.flatnonzero(count < capacities)
        if remaining < len(available):
            available = rng.choice(available, remaining, replace=False)
        count[available] += 1
        remaining -= len(available)
    return rng.permutation(np.concatenate([p[:n] for p,n in zip(pools,count)]))


def score(y, prediction):
    cm = confusion_matrix(y,prediction,labels=np.arange(8))
    precision,recall,f1,_ = precision_recall_fscore_support(y,prediction,labels=np.arange(8),average="macro",zero_division=0)
    return dict(samples=len(y), accuracy=float(cm.trace()/cm.sum()), macro_precision=precision,
                macro_recall=recall, macro_f1=f1, normal_far=float(cm[0,1:].sum()/cm[0].sum()),
                missed_fault_rate=float(cm[1:,0].sum()/cm[1:].sum()), confusion=cm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ratio", choices=(1,3,5,10,20,40,100,200), type=int, default=200)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--two-stage",action="store_true")
    p.add_argument("--retain-instrument-alarm",action="store_true",
                   help="Sensitivity run with the original S2 Active Fault input")
    args=p.parse_args()
    raw = HERE/"sources"/"ashrae"/"prepared"/"raw.npz"
    suffix="_with_instrument_alarm" if args.retain_instrument_alarm else ""
    out = HERE/'Output'/'figure1_he'/'RP1043'/f'IR_{args.ratio}{suffix}'/f'seed_{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    batch, lr = {1:(512,.005),3:(256,.001),5:(256,.001),10:(128,.001),20:(128,.001),
                 40:(128,.0005),100:(64,.0005),200:(64,.0005)}[args.ratio]
    cfg=SimpleNamespace(epochs=30, lr=lr, seed=args.seed, batch_size=batch, direction=f"RP1043_IR{args.ratio}")
    torch.set_num_threads(3)
    configure_training(args.seed)
    with np.load(raw,allow_pickle=False) as z:
        x,y,g,severity,fid,row=(z[k].copy() for k in ("x","y","group","severity","file_id","row"))
        if tuple(z['columns'][42:44]) != ('Unit Status','Active Fault'):
            raise ValueError('Unexpected raw diagnostic column order')
        # Keep the prespecified IR=200 minute-block partition fixed. The other
        # ratios use separate deterministic streams, as described in §3.3.
        partition_seed=args.seed if args.ratio==200 else np.random.SeedSequence([args.seed,args.ratio])
        partition=groupsplit(z,partition_seed)
    y=PAPER_CODE[y]
    # S2 lists instrument status and active fault, not file-level fault metadata.
    # An active alarm must not transmit a diagnosis to its own classifier.
    active_alarm_values=np.unique(x[:,43][np.isfinite(x[:,43])])
    unit_status_values=np.unique(x[:,42])
    alarm_varies=len(active_alarm_values)>1
    masked=alarm_varies and not args.retain_instrument_alarm
    if alarm_varies:
        # Use the same rows in the 64-input and masked-input sensitivity runs.
        # Exclude any repeats visible after removing the diagnostic alarm.
        masked_input=x.copy()
        masked_input[:,43]=0
        signatures=pd.util.hash_pandas_object(pd.DataFrame(masked_input),index=False)
        duplicated=signatures.duplicated(keep=False).to_numpy()
        partition[duplicated]=-1
        if masked:
            x=masked_input
        del masked_input
    else:
        duplicated=np.zeros(len(y),dtype=bool)
    chosen=[]
    n_by_class=[]
    for split in (0,1,2):
        by_class=[]
        for label in range(8):
            required=(9600 if label==0 else 9600//args.ratio) if split==0 else 1200
            raw_label=int(np.flatnonzero(PAPER_CODE==label)[0])
            keys=[args.seed,split,raw_label] if args.ratio==200 else [args.seed,args.ratio,split,raw_label]
            rng=np.random.default_rng(np.random.SeedSequence(keys))
            ids=sample(np.flatnonzero((y==label)&(partition==split)),g,required,rng)
            if label and len(np.unique(severity[ids])) != 4:
                raise ValueError(f"Missing fault severity in label {label} split {split}")
            by_class.append(ids)
        chosen.append(np.concatenate(by_class))
        n_by_class.append([len(i) for i in by_class])
    tr,va,te=chosen
    if len(np.unique(np.concatenate(chosen))) != sum(map(len,chosen)):
        raise ValueError("Partition row IDs overlap")
    split_csv=pd.DataFrame(dict(id=np.concatenate(chosen),split=np.repeat(["train","val","test"],list(map(len,chosen)))))
    rid=split_csv.id.to_numpy()
    split_csv=split_csv.assign(file_id=fid[rid],row=row[rid],label=y[rid],condition=g[rid],severity=severity[rid])
    path=out/"split.csv"
    if path.exists():
        previous=pd.read_csv(path)
        if list(previous.columns)!=list(split_csv.columns) or not np.array_equal(previous.to_numpy(),split_csv.to_numpy()):
            raise ValueError('Existing weights belong to a different data partition')
    split_csv.to_csv(path,index=False)
    # Omit exported metadata from features. Check that no identical input vector
    # is shared across partitions after masking any active diagnostic code.
    feature_hash=pd.util.hash_pandas_object(pd.DataFrame(x[rid]),index=False)
    share=pd.DataFrame(dict(digest=feature_hash, part=split_csv.split)).groupby("digest").part.nunique()
    if (share>1).any():
        raise ValueError("Duplicate input vector across partitions")
    med=np.nanmedian(x[tr],axis=0)
    x=np.where(np.isfinite(x),x,med)
    mu=x[tr].mean(axis=0,dtype="float64"); sd=x[tr].std(axis=0,dtype="float64"); sd[sd<1e-8]=1.
    x=((x-mu)/sd).astype("float32")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    common.save_json(out/"normalization.json",dict(median=med, mean=mu, std=sd))
    common.save_json(out/"protocol.json",dict(raw_sha256=common.sha256(raw),split_sha256=common.sha256(out/"split.csv"),
                       counts=n_by_class, input_variables=x.shape[1], ratio=args.ratio,
                       conditions_per_class_per_split=27, fault_severities_per_class_per_split=4,
                       distinct_vectors_across_partitions=True, active_fault_original_values=active_alarm_values,
                       active_fault_column_masked=masked, duplicate_rows_excluded_after_alarm_mask=int(duplicated.sum()),
                       unit_status_original_values=unit_status_values,
                       split_method="disjoint minute blocks, stratified by condition and severity, shape table 3",
                       config=vars(cfg),classes=PAPER_NAMES,prepare_code_to_paper_code=PAPER_CODE,
                       fp32=True,tf32=False,deterministic_torch=True,he_initialization='normal fan_in ReLU'))
    x_train,y_train,x_val,y_val,x_test=[torch.as_tensor(arr,device="cuda") for arr in (x[tr],y[tr].astype("int64"),x[va],y[va].astype("int64"),x[te])]
    hard=torch.tensor([6,7],device="cuda")
    stages=(0,1,2) if args.two_stage else (0,)
    predictions={}
    if (out/'predictions.csv').exists():
        previous=pd.read_csv(out/'predictions.csv')
        if not np.array_equal(previous.id,te):
            raise ValueError('Incompatible prediction IDs')
        predictions={col:previous[col].to_numpy() for col in previous if col not in ('id','file_id','row','label')}
    for stage in stages:
        torch.manual_seed(args.seed+1000*stage)
        model=train_stage(stage,x_train,y_train,x_val,y_val,hard,cfg,out)
        if stage==0:
            prediction=infer(model,x_test,batch).cpu().numpy().argmax(1)
            common.save_json(out/"single_stage_metrics.json",score(y[te],prediction))
            predictions["single_stage_prediction"]=prediction
        elif stage==1:
            vbin=infer(model,x_val,batch)[:,1].cpu().numpy()
            binary=model
        else:
            vprob=infer(model,x_val,batch).cpu().numpy()
            thresholds=calibrate(vbin,vprob,y[va],hard.cpu().numpy())
            common.save_json(out/"thresholds.json",dict(zip(("t_low","t_high","t2","t2_hard"),thresholds)))
            from routed_inference import predict_routed
            routed=predict_routed(binary,model,x_test,batch,hard.cpu().numpy(),thresholds)
            prediction=routed['prediction']
            common.save_json(out/"two_stage_metrics.json",score(y[te],prediction))
            predictions["two_stage_prediction"]=prediction
            predictions.update({key:arr for key,arr in routed.items() if key!='prediction'})
        pd.DataFrame(dict(id=te,file_id=fid[te],row=row[te],label=y[te],**predictions)).to_csv(out/"predictions.csv",index=False)


if __name__=="__main__":
    main()
