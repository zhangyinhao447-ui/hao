"""Locate local class overlap before Tucker compression, after compression, and after transfer."""
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from local_reference import exp,old,old_paths,csv
from pair_readout import anchored_coordinates


def main():
    meta,mu,tensor=exp.data()
    paths=old_paths(5)
    _,_,rank=exp.params(5)
    with np.load(paths["E"]) as z,np.load(paths["boundary"]) as b:
        tr,te,y,x,v=[z[k] for k in ("tr","te","source_y","source_x","target_x")]
        failed=(meta.stage_code.to_numpy()[te]==0)&(b["pred_mono_42"]==1)
        state={f"{a}{i}":z[f"{a}{i}"] for a in ("U","M") for i in (1,2,3)}
    dom=meta.tool.to_numpy()[tr]
    f=exp.tensors_for_fold(mu,tensor,tr,te,y,dom,rank)
    identity={**state,**{f"M{i}":np.eye(tensor.shape[i]) for i in (1,2,3)}}
    neutral,query,_=anchored_coordinates(f,identity,1.)
    comparisons=dict(raw_source_scaled=(f.s.numpy().reshape(len(tr),-1),f.t.numpy().reshape(len(te),-1)),
        source_Tucker_B=(f.baseline[0][:,3:],f.baseline[1][:,3:]),
        E_basis_no_source_map=(neutral[:,3:],query[:,3:]),E_shared=(x[:,3:],v[:,3:]),
        global_statistics=(x[:,:3],v[:,:3]))
    q=np.load(old.HERE/"process_conditions.npy")
    source_q=q[tr]
    center=np.median(source_q,axis=0)
    floor=np.array([old.gan.Q_FLOORS[0],old.gan.Q_FLOORS[1]*center[1]])
    scale=np.maximum(np.quantile(source_q,.75,axis=0)-np.quantile(source_q,.25,axis=0),floor)
    qdist=cdist((q[te[failed]]-center)/scale,(source_q-center)/scale)
    detail=[]
    condition_control=[]
    for name,(sx,tv) in comparisons.items():
        dist=cdist(tv[failed],sx)
        for i,row in enumerate(np.flatnonzero(failed)):
            nn=np.argsort(dist[i],kind="stable")[:15]
            e=(y[nn]==0).sum()
            detail.append(dict(representation=name,file=meta.file.iloc[te[row]],run=meta.run.iloc[te[row]],
                early_neighbours=e,middle_neighbours=(y[nn]==1).sum(),late_neighbours=(y[nn]==2).sum(),
                t4_neighbours=(dom[nn]==4).sum(),t6_neighbours=(dom[nn]==6).sum(),
                source_majority_early=e>=8,closest_stage=y[nn[0]]))
            if name in ("global_statistics","E_shared"):
                eligible=np.flatnonzero(qdist[i]<=1.5)
                assert len(eligible)>=15
                matched=eligible[np.argsort(dist[i,eligible],kind="stable")[:15]]
                condition_control.append(dict(representation=name,file=meta.file.iloc[te[row]],eligible=len(eligible),
                    eligible_early=int((y[eligible]==0).sum()),original_early=e,matched_early=int((y[matched]==0).sum()),
                    identical_neighbour_lists=np.array_equal(nn,matched)))
    csv(detail,"T5原始张量与投影邻域对照.csv")
    csv(condition_control,"T5工况相近源邻居核验.csv")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
