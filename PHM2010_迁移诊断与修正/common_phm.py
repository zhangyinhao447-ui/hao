"""Shared split and matched late-only training for the PHM transfer audit."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "PHM2010_四组跨刀消融"
sys.path.insert(0,str(PREVIOUS))
import phm_four as prior

exp, four, CACHE = prior.exp, prior.four, prior.CACHE
SEEDS = four.SEEDS


def split(held):
    ids = pd.read_csv(CACHE/"cuts.csv",usecols=["signal_row","tool"])
    tr,te = np.flatnonzero(ids.tool!=held),np.flatnonzero(ids.tool==held)
    src = pd.read_csv(CACHE/"cuts.csv",usecols=["signal_row","tool","run","stage_code","wear"]).iloc[tr].reset_index(drop=True)
    y,d = src.stage_code.to_numpy(),src.tool.to_numpy()
    assert len(tr)==630 and len(te)==315 and held not in d and set(np.unique(d))==set(prior.TOOLS)-{held}
    np.testing.assert_array_equal(src.signal_row,tr)
    lock=json.loads((PREVIOUS/f"results/C{held}/fold.json").read_text(encoding="utf8"))
    return tr,te,src,y,d,tuple(tuple(v) for v in lock["keys"]),tuple(lock["rank"]),lock["lock"]


def arrays():
    return tuple(np.load(CACHE/(k+".npy"),mmap_mode="r") for k in ("means","fluctuation","waves"))


def read_scores(x,v,y,d,keys,cfg):
    score=exp.fuse(exp.readout(x,v,y,keys),cfg["weight"])
    votes,_=four.local.fractions(x,v,y,d)
    guard=four.measured_side(score,votes,cfg)
    return four.decision_pair(score,guard)[1],guard


def generated(x,v,src,held,keys,cfg,spectra,guard,root,tag):
    y=src.stage_code.to_numpy()
    banks=prior.banks_for(src,x,held,spectra)
    with np.load(PREVIOUS/f"results/C{held}/plan.npz") as plan:
        for key in ("left","right","donor","wear","wear_fraction","time_fraction"):
            np.testing.assert_allclose(np.concatenate([g[key] for g in banks[1]]),plan[key],rtol=0,atol=0)
    outputs={}
    for seed in SEEDS:
        anchor,core,spec,step,logs=prior.head.train_source_generation(x,y,keys,*banks,seed)
        margin,_=four.augmented_scores(x,v,y,keys,cfg["weight"],anchor,core)
        plain,pred=four.decision_pair(four.votes(margin),guard)
        outputs[f"{tag}_{seed}"]=pred
        np.savez_compressed(root/f"{tag}_{seed}_features.npz",mu=anchor[:,:3],core=core,
                            spectrum=spec,step=step,plain=plain,pred=pred)
        prior.dump(root/f"{tag}_{seed}_training.json",logs)
        print(f"C{held} {tag} seed {seed} trained",flush=True)
    return outputs

