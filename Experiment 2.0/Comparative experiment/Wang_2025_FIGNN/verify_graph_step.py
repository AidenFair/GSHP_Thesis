"""Compare captured and eager parameter updates including an incomplete tail batch."""
import copy
import time
import numpy as np
import torch
from torch.nn import functional as F
from graph_step import FixedBatchGradients
from train import CACHE,ROOT,Unit,FIGNN,split,source_stats,dump


def main():
    root=ROOT/"Output"/"FIGNN_C"
    with np.load(root/"seed_23"/"303to304"/"graph.npz") as g:
        m=FIGNN(torch.from_numpy(g["access"]),torch.from_numpy(g["initial_weights"]),4).cuda()
    raw=np.load(CACHE/"303"/"features.npy",mmap_mode="r")
    train=split("303","train"); mean,sd=source_stats(raw,train)
    unit=Unit(raw,mean,sd)
    ep=torch.as_tensor(train["endpoint"],device="cuda")
    labels=torch.as_tensor(train["label"],device="cuda")
    eager=copy.deepcopy(m); original=torch.optim.Adam(eager.parameters(),lr=.05,eps=1e-7)
    fast=torch.optim.Adam(m.parameters(),lr=.05,eps=1e-7)
    captured=FixedBatchGradients(m,fast,512)
    shuffled=torch.randperm(len(ep),generator=torch.Generator().manual_seed(77)).cuda()
    maximum_errors=[]
    for i,n in enumerate((512,512,512,512,512,336,512,512)):
        ix=shuffled[i*512:i*512+n]; x,y=unit.windows(ep[ix]),labels[ix]
        original.zero_grad(set_to_none=True)
        loss=F.cross_entropy(eager(x),y); loss.backward(); eager.ramp.grad.mul_(.25);original.step()
        observed=captured(x,y)
        error=max(float((p-q).abs().max()) for p,q in zip(eager.parameters(),m.parameters()))
        maximum_errors.append(error)
        if error!=0 or float((observed-loss.detach()).abs())!=0:
            raise RuntimeError(f"Parameter or loss mismatch in step {i}: {error}")
    timings={}
    for name in ("eager","capture"):
        torch.cuda.synchronize(); start=time.monotonic()
        for i in range(64):
            ix=shuffled[i*512:i*512+512];x,y=unit.windows(ep[ix]),labels[ix]
            if name=="capture":
                captured(x,y)
            else:
                original.zero_grad(set_to_none=True);loss=F.cross_entropy(eager(x),y);loss.backward()
                eager.ramp.grad.mul_(.25);original.step()
        torch.cuda.synchronize()
        timings[name]=time.monotonic()-start
    error=max(float((p-q).abs().max()) for p,q in zip(eager.parameters(),m.parameters()))
    if error!=0:
        raise RuntimeError(f"Accumulated parameter mismatch after 72 updates: {error}")
    measurements=dict(max_parameter_errors=maximum_errors,after_72_updates=error,
                      seconds_per_64_batches=timings,torch=torch.__version__)
    dump(root/"ten_seeds"/"graph_step_parity.json",measurements)
    print(measurements,flush=True)


if __name__=="__main__":
    main()
