"""Reconstruct the paper's four severity-specific RP-1043 experiments."""
from pathlib import PurePosixPath
from zipfile import ZipFile
import hashlib
import argparse
from sklearn.metrics import confusion_matrix
from train import (ROOT, JI, MCGAT, CapturedStep, extract, predict, common,
                   torch, np, pd, atomic_save)
import rp1043_prepare as reader


NAMES = ["PRE","PRC","kW","TRC_sub","Tsh_suc","Tsh_dis","TEA","TCA",
         "TEI-TEO","TCO-TCI","kW/Ton","TO_sump","TO_feed"]
FILES = [
    ["normal1"]*4,
    ["cf12","cf20","cf30","cf45"],
    ["rl10","rl20","rl30","rl40"],
    ["ro10","ro20","ro30","ro40"],
    ["fwe10","fwe20","fwe30","fwe40"],
    ["fwc10","fwc20","fwc30","fwc40"],
    ["eo14","eo32","eo50","eo68--unsteady test1"],
    ["nc1","nc2","nc3","nc5"],
]
EDGES = [(12,11),(12,2),(11,2),(2,4),(2,5),(4,0),(0,8),(0,6),(0,10),
         (6,10),(10,3),(10,1),(1,3),(1,5),(1,7),(1,9)]


def read_run(archive, member):
    book = reader.xlrd.open_workbook(file_contents=archive.read(member),on_demand=True)
    # xlrd initializes format records for these BIFF workbooks in sheet order.
    reader.operating_trials(book)
    sheet = book.sheet_by_name("Complete Data Set")
    header = [str(h).strip() for h in sheet.row_values(0)]
    raw = reader.numbers(sheet, list(range(len(header))))
    values = {k:raw[:,i] for i,k in enumerate(header)}
    values["TEI-TEO"] = values["TEI"] - values["TEO"]
    values["TCO-TCI"] = values["TCO"] - values["TCI"]
    x = np.column_stack([values[k] for k in NAMES])
    dt = np.diff(values["Time"], prepend=values["Time"][0])
    gaps = np.cumsum((dt < 5) | (dt > 15))
    ok = (values["Unit Status"] == 20) & (values["kW"] > 0) & np.isfinite(x).all(1)
    ends = np.arange(89,len(x))
    prefix = np.r_[0,ok.cumsum()]
    ends = ends[(prefix[ends+1]-prefix[ends-89]==90)&(gaps[ends]==gaps[ends-89])]
    if len(ends) < 380:
        raise ValueError(f"Fewer than 380 available windows in {member}")
    ends = ends[np.linspace(0,len(ends)-1,380).round().astype(int)]
    book.release_resources()
    return x, ends


def run(level, seed):
    out = ROOT/"Output"/"RP1043"/f"seed_{seed}"/f"LV{level}"
    out.mkdir(parents=True,exist_ok=True)
    common.seed_everything(seed)
    rng = np.random.default_rng(seed)
    path = reader.SOURCE/"ASHRAE_RP-1043.zip"
    if hashlib.md5(path.read_bytes()).hexdigest()!="390f7619c61c43b05f425f10c249aba8":
        raise ValueError("RP-1043 archive checksum mismatch")
    stems = [files[level-1] for files in FILES]
    runs = []
    training_rows = []
    shared = []
    with ZipFile(path) as archive:
        members = {PurePosixPath(a).stem:a for a in archive.namelist() if a.endswith(".xls")}
        for stem in stems:
            x, endpoints = read_run(archive, members[stem])
            shuffled = rng.permutation(endpoints)
            parts = np.split(shuffled,[266,323])  # 70/15/15 within each class
            train_mask = common.covered_rows(parts[0],len(x),window=90)
            test_mask = common.covered_rows(parts[2],len(x),window=90)
            training_rows.append(x[train_mask])
            shared.append(int((test_mask & train_mask).sum()))
            runs.append((x,parts))
    rows = np.concatenate(training_rows)
    scale = rows.std(0)
    scale[scale<1e-8]=1
    prep = [np.median(rows,axis=0),rows.mean(0),scale]
    sets=[]
    for split in range(3):
        feats=[]; labels=[]
        for label, (raw, parts) in enumerate(runs):
            feats.append(extract(raw,parts[split],prep,window=90))
            labels.extend([label]*len(parts[split]))
        sets.append((torch.cat(feats),torch.tensor(labels,device="cuda")))
    graph=torch.eye(len(NAMES),dtype=torch.bool)
    for i,j in EDGES:
        graph[i,j]=graph[j,i]=True
    model=MCGAT(graph,8).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5,fused=True,capturable=True)
    train_step=CapturedStep(model,opt)
    x,y=sets[0]
    best, best_epoch, history = -1.,0,[]
    for epoch in range(1,161):
        model.train()
        torch.manual_seed(seed+epoch)
        for batch in torch.randperm(len(y),device="cuda").split(32):
            train_step(x[batch],y[batch])
        pred=predict(model,sets[1][0])
        acc=(pred==sets[1][1]).float().mean().item()
        history.append(acc)
        if acc>best:
            best,best_epoch=acc,epoch
            atomic_save(out/"best.pt",model.state_dict())
        if epoch-best_epoch >= 20: break
    model.load_state_dict(torch.load(out/"best.pt",weights_only=True))
    preds=predict(model,sets[2][0]).cpu().numpy()
    result = pd.DataFrame({"run":np.repeat(stems,57),"excel_row":np.concatenate([p[2]+2 for _,p in runs]),
                           "truth":sets[2][1].cpu().numpy(),"prediction":preds})
    result.to_csv(out/"predictions.csv",index=False)
    cm=confusion_matrix(result.truth,result.prediction,labels=range(8))
    metrics=dict(level=level,accuracy=cm.trace()/cm.sum(),macro_f1=np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))),
                 macro_recall=np.mean(cm.diagonal()/cm.sum(1)),confusion=cm,best_epoch=best_epoch,
                 validation_accuracy=best,history=history,seed=seed,
                 features=NAMES,edges=EDGES,runs=stems,overlapping_train_test_raw_rows=shared,
                 original_table8_accuracy=[.9452,.9738,.9806,.9931][level-1])
    common.save_json(out/"metrics.json",metrics)
    print(level, metrics["accuracy"],metrics["macro_f1"],best_epoch,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--levels",type=int,nargs="+",default=[1,2,3,4],choices=[1,2,3,4])
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    for level in args.levels:
        run(level,args.seed)
