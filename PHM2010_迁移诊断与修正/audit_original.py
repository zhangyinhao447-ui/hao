"""Isolate the original shared mapping and class term. No target truth in training."""
import argparse
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common_phm import HERE,PREVIOUS,prior,exp,split,arrays,read_scores,generated


def run(held):
    tr,te,src,y,d,keys,rank,cfg=split(held)
    mu,tensor,waves=arrays()
    f=exp.tensors_for_fold(mu,tensor,tr,te,y,d,rank)
    root=HERE/"original"/f"C{held}"
    root.mkdir(parents=True,exist_ok=True)
    spectra=prior.source_coordinates(src,waves)
    out=dict(test=te)
    for mode in ("source","shared","stage"):
        if mode=="source":
            x,v=f.baseline
        else:
            x,v,_,_,_=exp.fit_shared(f,y,d,keys,conditional=mode=="stage")
        pred,guard=read_scores(x,v,y,d,keys,cfg)
        out[mode+"_real"]=pred
        if mode=="shared":
            out.update(generated(x,v,src,held,keys,cfg,spectra,guard,root,"shared"))
        else:
            for seed in prior.four.SEEDS:
                with np.load(PREVIOUS/f"results/C{held}/seed_{seed}.npz") as z:
                    if mode=="source":
                        np.testing.assert_array_equal(pred,z["tucker_common"])
                    out[f"{mode}_{seed}"]=z[("generated" if mode=="source" else "full")+"_common"]
    np.savez_compressed(root/"pred.npz",**out)
    print(f"C{held} original decomposition complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("held",type=int,choices=prior.TOOLS)
    arg=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(arg.held)
