"""Check 63 raw windows with a separate non-batched, double-precision forward pass."""
import json
from zipfile import ZipFile
from replay import HERE, ARCHIVE, WEIGHTS, table, h5py, pd, np, threadpool_limits


def reference(window, ramp, mask, w):
    def phi(x):
        z=np.empty_like(x)
        i=x<=.5
        a=x[i]
        z[i]=((26/7-13/5)*a+(27/10-13/7))*a*a+.3*a
        a=x[~i]
        z[~i]=((2/7-1/5)*a+(3/10-17/7))*a*a+(.9+22/7)*a-1.
        return z

    def norm(matrix):
        low=matrix.min(1,keepdims=True)
        a=(matrix-low+1e-8)/(matrix.max(1,keepdims=True)-low+1e-8)
        return a/np.linalg.norm(a,ord=1,axis=1,keepdims=True)

    obs=np.tanh(window*ramp)
    x=np.vstack((phi(np.r_[obs.clip(0),(-obs).clip(0)]),np.full((40,50),1e-8)))
    for _ in range(4):
        x=phi(norm(norm(w*x.mean(1)[None,:])*mask)@x)
    return x[208:229].mean(1)


def check():
    saved=pd.read_csv(HERE/"predictions.csv").set_index(["truth","filtered_start"])
    results=json.loads((HERE/"results.json").read_text())
    assert len(saved)==21*695==results["all_eligible"]["samples"] and saved.index.is_unique
    rng=np.random.RandomState(23)
    worst=0.
    correct=0
    keys=[f"m{j:02d}" for j in range(21)]
    with ZipFile(ARCHIVE) as z, h5py.File(WEIGHTS) as h:
        weights=[h[n][...].astype("float64") for n in ("fuzlayer/fuz_w:0","graphlayer/Variable:0","graphlayer/gra_weight:0")]
        normal=table(z,0)
        for fault in range(21):
            raw=table(z,fault)
            filtered=(raw[:,:-2]+raw[:,1:-1]+raw[:,2:])/3
            filtered=(filtered-normal.mean(1)[:,None])/normal.std(1)[:,None]
            filtered+=rng.uniform(-.1,.1,size=filtered.shape)
            diff=np.diff(filtered,axis=1)
            joined=np.vstack((filtered[:,2:-1],(diff[:,:-2]+diff[:,1:-1]+diff[:,2:])/3))
            for start in [160,507,854]:
                score=reference(joined[:,start:start+100:2],*weights)
                row=saved.loc[(fault,start)]
                worst=max(worst,np.abs(score-row[keys].to_numpy(float)).max())
                assert score.argmax()==row.top_class and (score.max()>.5)==row.paper_threshold_accepted
                correct+=1
    assert worst<3e-4
    record=dict(identical_classes_and_threshold_decisions=correct, largest_membership_abs_error=worst,
                checked_starts=[160,507,854], all_saved_reference_count=len(saved))
    (HERE/"independent_check.json").write_text(json.dumps(record,indent=2))
    print(record)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        check()
