"""Recompute locked predictions with permuted target rows; replay one full GAN seed."""
import importlib.util
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common_phm import HERE,prior,exp,split,arrays,read_scores

spec=importlib.util.spec_from_file_location("phm_first_repair",HERE/"run_fix.py")
initial=importlib.util.module_from_spec(spec)
spec.loader.exec_module(initial)


def verify():
    mu,legacy,waves=arrays()
    order=np.load(HERE/"features/orders.npy",mmap_mode="r")
    checks=[]
    for t in prior.TOOLS:
        tr,te,src,y,d,keys,rank,cfg=split(t)
        for track in ("force","seven"):
            root=HERE/f"revised/{track}/C{t}"
            choice=json.loads((root/"lock.json").read_text(encoding="utf8"))["choice"]
            feat=order[:,:3] if track=="force" else order
            tensor=initial.build_views(mu,legacy,order)[choice["view"]]
            shuffled=np.random.default_rng(77411).permutation(te)
            anon=shuffled[exp.old.anonymous_order(mu[shuffled],feat[shuffled,:,-1,-1])]
            back=np.argsort(anon)
            np.testing.assert_array_equal(anon[back],te)
            ref=initial.phase(mu,feat,tr,anon,src)
            checked=False
            for m,a,x,v,_ in initial.models(mu,tensor,tr,anon,src,keys,rank,cfg,choice["normalize"],ref,
                                  [] if choice["mode"]=="anchor" else [choice["mode"]]):
                if (m,a)!=(choice["mode"],choice["strength"]):
                    continue
                pred,guard=read_scores(x,v,y,d,keys,cfg)
                with np.load(root/"pred.npz") as z:
                    np.testing.assert_array_equal(pred[back],z["full_real"])
                    if t==1 and track=="force":
                        banks=prior.banks_for(src,x,t,prior.source_coordinates(src,waves))
                        anchor,core,side,step,_=prior.head.train_source_generation(x,y,keys,*banks,42)
                        margins,_=prior.four.augmented_scores(x,v,y,keys,cfg["weight"],anchor,core)
                        actual=prior.four.decision_pair(prior.four.votes(margins),guard)[1]
                        np.testing.assert_array_equal(actual[back],z["full_42"])
                        with np.load(root/"full_42_features.npz") as old:
                            for val,k in ((anchor[:,:3],"mu"),(core,"core"),(side,"spectrum"),(step,"step")):
                                np.testing.assert_allclose(val,old[k],rtol=1e-7,atol=1e-7)
                checked=True;break
            assert checked
            checks.append(dict(held=t,track=track,n_target=len(te),all_real_predictions_identical=True,
                               seed42_retrained=bool(t==1 and track=="force")))
    prior.dump(HERE/"目标顺序打乱复核.json",checks)
    print("Six permutation checks and a full C1 seed-42 replay passed.",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):verify()
