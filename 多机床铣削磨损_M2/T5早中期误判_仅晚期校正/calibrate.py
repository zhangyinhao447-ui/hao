"""Select the uncertainty band and donor agreement using only the two available source tools."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,f1_score
from threadpoolctl import threadpool_limits

from local_reference import HERE, OUT, K, old, exp, gen, old_paths, verified, fractions, reference_side, fuse_gap, combine, csv

BANDS = (.125,.25,.5,1.)
QUORUMS = (10,12,15)
GRID = [(0.,K+1)]+[(b,q) for b in BANDS for q in QUORUMS]


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,mu,tensor=exp.data()
    protocol=dict(grid=GRID,k=K,features="overall statistics in the original source-fitted units",
                  primary="retain old late gate, freeze original measured fused early-minus-middle margin; within the source-selected margin band require at least q of 15 real E/M neighbours in EACH donor to support the same class",
                  selection="includes disabled. Maximise mean of (accuracy+macro-F1)/2 over the two source-tool directions, then worst direction, fewer changed predictions, narrower band and stronger quorum",
                  input="anonymous target signal only; target stage, wear, feed, file ID, run, position and time are not classifier inputs",
                  arms="real/time/wear/single/two/mono; original per-tool augmentation quotas, unit weights, late only, three matched seeds",
                  files={p.name:old.base.digest(p) for p in (Path(__file__), HERE/"local_reference.py",Path(exp.__file__),Path(gen.__file__))})
    old.write_json(OUT/"protocol.json",protocol)
    allscores,selected=[],{}
    for held in (4,5,6):
        spec,keys,rank=exp.params(held)
        sources=sorted(spec["sources"])
        assert set(sources)=={4,5,6}-{held}
        baseline=verified(old_paths(held)["E"])
        weight=baseline["weight"]
        foldrows=[]
        for donor,val in (sources,sources[::-1]):
            tr=np.flatnonzero(meta.tool==donor)
            ev=np.flatnonzero(meta.tool==val)
            y=meta.stage_code.to_numpy()[tr]
            dom=meta.tool.to_numpy()[tr]
            f=exp.tensors_for_fold(mu,tensor,tr,ev,y,dom,rank)
            x,v,_,_,_=exp.fit_shared(f,y,dom,keys,True)
            sc=exp.readout(x,v,y,keys)
            gap=fuse_gap(sc,weight)
            gate=exp.fuse(sc,weight).argmax(1)
            votes,_=fractions(x,v,y,dom)
            truth=meta.stage_code.to_numpy()[ev]
            for band,quorum in GRID:
                pred=combine(gate,reference_side(gap,votes,band,quorum))
                acc=100*accuracy_score(truth,pred)
                macro=100*f1_score(truth,pred,labels=[0,1,2],average="macro")
                foldrows.append(dict(held=held,source=donor,validation=val,band=band,quorum=quorum,
                    acc=acc,macro=macro,objective=(acc+macro)/2,changed=int((pred!=gate).sum()),
                    early_rec=100*np.mean(pred[truth==0]==0),middle_to_early=int(((truth==1)&(pred==0)).sum())))
        allscores.extend(foldrows)
        group=pd.DataFrame(foldrows).groupby(["band","quorum"],as_index=False).agg(
            mean=("objective","mean"),worst=("objective","min"),changed=("changed","sum"))
        best=group.sort_values(["mean","worst","changed","band","quorum"],
                               ascending=[False,False,True,True,False]).iloc[0]
        selected[str(held)]=dict(sources=sources,band=float(best.band),quorum=int(best.quorum),weight=float(weight),
            real_mapping=baseline["sha256"],source_mean=float(best["mean"]),source_worst=float(best.worst))
        print(f"T{held} source lock {selected[str(held)]}",flush=True)
    csv(allscores,"源刀双向互验.csv")
    old.write_json(OUT/"locked.json",dict(protocol=old.base.digest(OUT/"protocol.json"),
        selection_file=old.base.digest(HERE/"源刀双向互验.csv"),folds=selected))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
