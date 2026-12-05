"""Independent author-checkpoint replay on the TE files cited by Wang et al."""
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"
import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "tennessee-eastman-profBraatz-master.zip"
WEIGHTS = HERE.parent / "sources/FIGNN-main/record/GC_itime_4model.h5"
PAPER_ACR = np.array([1.,1.,1.,.98,1.,1.,1.,1.,.99,.84,.94,1.,.99,1.,1.,.92,.97,1.,.92,.96,1.])


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(archive, fault):
    entry = f"tennessee-eastman-profBraatz-master/d{fault:02}_te.dat"
    with archive.open(entry) as handle:
        raw = np.loadtxt(handle).T
    assert raw.shape == (52,960)
    return raw


def make_windows(raw, mu, sd, rng):
    average = np.ones(3) / 3
    measured, diff = [], []
    for j, channel in enumerate(raw):
        smooth = (np.convolve(channel, average, mode="valid") - mu[j]) / sd[j]
        smooth += (2*rng.rand(len(smooth)) - 1)*.1
        measured.append(smooth[2:-1])
        delta = np.convolve(smooth, [1,-1], mode="valid")
        diff.append(np.convolve(delta, average, mode="valid"))
    data = np.vstack((measured,diff))
    starts = np.arange(160, data.shape[1]-100)
    windows = np.stack([data[:,i:i+100:2] for i in starts]).astype("f4")
    return starts, windows


def activate(x):
    a = -1.
    lo = (-26*a/7-13/5)*x**3 + (13*a/7+27/10)*x**2 + .3*x
    hi = (-2*a/7-1/5)*x**3 + (17*a/7+3/10)*x**2 + (.9-22*a/7)*x + a
    return np.where(x <= .5, lo, hi)


def normalize(x):
    low, high = x.min(axis=-1,keepdims=True), x.max(axis=-1,keepdims=True)
    scaled = (x-(low-1e-8))/(high-low+1e-8)
    return scaled/np.abs(scaled).sum(axis=-1,keepdims=True)


def classify(windows, ramp, mask, weights):
    memberships = np.tanh(windows*ramp)
    base = np.concatenate((memberships.clip(0), (-memberships).clip(0)),axis=1)
    ground = activate(base)
    hidden = np.full((len(windows),40,50),1.e-8,dtype="f4")
    state = np.concatenate((ground, hidden), axis=1)
    for idx in range(4):
        rows = slice(208,229) if idx==3 else slice(None)
        edge = normalize(weights[rows][None]*state.mean(-1)[:,None])
        edge = normalize(edge*mask[rows][None])
        state = activate(edge@state)
    out=state.mean(-1)
    assert out.shape==(len(windows),21) and np.isfinite(out).all()
    return out


def measure(frame):
    truth, top, accepted = frame.truth.to_numpy(),frame.top_class.to_numpy(),frame.paper_threshold_accepted.to_numpy()
    forced = confusion_matrix(truth,top,labels=range(21))
    truecounts = np.bincount(truth,minlength=21)
    accepting = np.bincount(truth[accepted & (top==truth)],minlength=21)
    reject_normal = np.where(accepted,top,0)
    # The paper defines a successful decision for maximum truth >0.5.
    # Its text does not specify how it scores a sample with no accepted class.
    return dict(samples=len(truth),each_class=truecounts.tolist(),argmax_accuracy=float(np.mean(truth==top)),
                accepted=int(accepted.sum()),coverage=float(accepted.mean()),
                threshold_accepted_and_correct_over_all=float(accepting.sum()/len(truth)),
                threshold_correct_given_acceptance=float(accepting.sum()/accepted.sum()) if accepted.any() else None,
                below_threshold_mapped_to_normal_accuracy=float(np.mean(reject_normal==truth)),
                threshold_accepted_correct_per_class=(accepting/truecounts).tolist(),
                argmax_confusion=forced.tolist())


def main():
    rng = np.random.RandomState(23)
    with h5py.File(WEIGHTS,"r") as weights:
        args = tuple(weights[n][...] for n in ("fuzlayer/fuz_w:0","graphlayer/Variable:0","graphlayer/gra_weight:0"))
    assert [a.shape for a in args]==[(104,1),(248,248),(248,248)]
    data=[]
    with ZipFile(ARCHIVE) as archive:
        revision=archive.comment.decode()
        reference=table(archive,0)
        mean,sd=reference.mean(1),reference.std(1)
        assert (sd>0).all()
        for fault in range(21):
            starts,wins=make_windows(table(archive,fault),mean,sd,rng)
            out=np.concatenate([classify(wins[k:k+16],*args) for k in range(0,len(wins),16)])
            result=pd.DataFrame(dict(truth=fault,filtered_start=starts,
                        top_class=out.argmax(1),highest_membership=out.max(1),
                        paper_threshold_accepted=out.max(1)>.5))
            for j in range(21):
                result[f"m{j:02}"]=out[:,j]
            data.append(result)
    frame=pd.concat(data,ignore_index=True)
    frame.to_csv(HERE/"predictions.csv",index=False)
    report=dict(seed_for_ldata1_uniform_noise=23, checkpoint=WEIGHTS.name,
        checkpoint_sha256=sha256(WEIGHTS), dataset_url="https://github.com/camaramm/tennessee-eastman-profBraatz",
        snapshot_commit=revision, dataset_zip_sha256=sha256(ARCHIVE), 
        authors_table_iii_reported_mean_acr=.9810, authors_table_iii_per_class=PAPER_ACR.tolist(),
        all_eligible=measure(frame), first_100_each=measure(frame.groupby("truth",sort=False).head(100)),
        csv_sha256=sha256(HERE/"predictions.csv"))
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print([(k,{n:v for n,v in report[k].items() if not isinstance(v,list)}) for k in ("all_eligible","first_100_each")])


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
