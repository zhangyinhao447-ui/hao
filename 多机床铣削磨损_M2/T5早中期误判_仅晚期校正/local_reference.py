"""Real-source calibration of the early/middle decision in the existing two-SVM readout."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
FIX = HERE.parent / "完整方案诊断与修正_v1"
sys.path.insert(0, str(FIX))
from pair_readout import exp, gen, old, verified

OUT = HERE / "results"
K = 15
SEEDS = gen.SEEDS
ARMS = ("real", "time", "wear", "single", "two", "mono")


def fractions(source, query, labels, domains, columns=slice(None, 3), k=K):
    """One vote fraction per real donor; use only measured members of the two candidate classes."""
    donors = np.unique(domains)
    votes, radii = [], []
    for donor in donors:
        loc = np.flatnonzero((domains == donor) & np.isin(labels,(0,1)))
        if len(loc) < k:
            raise ValueError(f"Fewer than {k} real early/middle neighbours for source {donor}")
        distance = cdist(query[:,columns], source[loc,columns], "sqeuclidean")
        idx = np.argsort(distance,axis=1,kind="stable")[:,:k]
        votes.append((labels[loc[idx]]==0).sum(1))
        radii.append(np.sqrt(np.take_along_axis(distance,idx[:,-1:],axis=1)[:,0]))
    return np.stack(votes,axis=1),np.stack(radii,axis=1)


def reference_side(gap, votes, band, quorum):
    """Only measured-source votes can switch the sign of an uncertain measured SVM score."""
    side = (gap < 0).astype(int)
    near = np.abs(gap) <= band
    side[near & (votes >= quorum).all(1)] = 0
    side[near & (K-votes >= quorum).all(1)] = 1
    return side


def fuse_gap(scores, weight):
    s = exp.fuse(scores, weight)
    return s[:,0]-s[:,1]


def combine(gate,side):
    return np.where(gate==2,2,side)


def csv(values,name):
    frame = values if isinstance(values,pd.DataFrame) else pd.DataFrame(values)
    frame.to_csv(HERE/name,index=False,encoding="utf-8-sig",float_format="%.10g")


def old_paths(held):
    return {**{k:exp.OUT/f"{p}_T{held}.npz" for k,p in (("E","baseline"),("F","F"),("G","G"),("H","H"))},
            "boundary":FIX/"results"/f"boundary_T{held}.npz"}
