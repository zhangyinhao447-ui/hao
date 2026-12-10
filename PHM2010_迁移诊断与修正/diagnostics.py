"""Offline diagnostics only. None of these target labels is used by the model code."""
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import torch
from common_phm import HERE,CACHE,exp,prior,split,arrays,read_scores
from transfer_fix import multi_project
from ordinal import sensor_summary,reference
import m1_wear_turnpoints as curve


def table(rows,path):
    pd.DataFrame(rows).to_csv(HERE/path,index=False,encoding="utf-8-sig",float_format="%.8f")


def data_gap():
    m2=HERE.parent/"多机床铣削磨损_M2/one_slice_per_run"
    info=[];stability=[]
    for domain,meta,means,turn in (("M2",m2/"per_tool_wear_stage_labels.csv",m2/"force_means.npy",m2/"turnpoints.json"),
                                   ("PHM",CACHE/"cuts.csv",CACHE/"means.npy",CACHE/"turnpoints.json")):
        df=pd.read_csv(meta).dropna(subset=["signal_row"]).sort_values("signal_row")
        curves=json.loads(turn.read_text(encoding="utf8"))
        cut={int(t):v.get("wear_knots_um",v.get("knot_wear_um")) for t,v in curves.items()}
        x=np.load(means)
        for d,g in df.groupby("tool"):
            src=df[df.tool!=d]
            measured=np.mean([v for t,v in cut.items() if t!=d],axis=0)
            fixed=np.digitize(g.wear,measured)
            y=g.stage_code.to_numpy()
            a=x[g.signal_row.to_numpy(int)]
            b=x[src.signal_row.to_numpy(int)]
            def clf():return make_pipeline(StandardScaler(),SVC(C=10.,gamma=.25/3))
            cross=clf().fit(b,src.stage_code).predict(a)
            blocks=(np.arange(len(y))//12)%5
            pred=np.full(len(y),-1)
            for group in range(5):
                ev=np.flatnonzero(blocks==group)
                tr=np.flatnonzero(cdist(np.arange(len(y))[:,None],ev[:,None]).min(1)>3)
                pred[ev]=clf().fit(a[tr],y[tr]).predict(a[ev])
            assert np.isin(pred,[0,1,2]).all()
            counts=np.bincount(y,minlength=3)
            time=g.run.to_numpy() if domain=="PHM" else g.cumulated_tool_contact_time.to_numpy()
            wear=g.wear.to_numpy()
            for block,left in enumerate(np.array_split(np.arange(len(g)),10)[1:-1],1):
                keep=np.ones(len(g),bool);keep[left]=False
                reestimated=curve.fits(time[keep],wear[keep])[2]["vb"]
                revised=np.digitize(wear,reestimated)
                stability.append(dict(dataset=domain,tool=d,missing_interior_block=block,
                         lower=reestimated[0],upper=reestimated[1],changed=int(np.sum(revised!=y)),
                         agreement=100*np.mean(revised==y)))
            info.append(dict(dataset=domain,tool=d,low=cut[d][0],high=cut[d][1],
                counts_early=counts[0],counts_mid=counts[1],counts_late=counts[2],
                source_low=measured[0],source_high=measured[1],
                source_threshold_on_measured_wear=accuracy_score(y,fixed)*100,
                force_cross=accuracy_score(y,cross)*100,force_within_blocked=accuracy_score(y,pred)*100,
                force_cross_macro=f1_score(y,cross,average="macro")*100,
                force_within_blocked_macro=f1_score(y,pred,average="macro")*100))
    table(info,"两数据集分界与有标签同刀诊断.csv")
    table(stability,"分界稳定性离线核验.csv")


def maps():
    mu,tensor,_=arrays()
    rows=[]
    for t in prior.TOOLS:
        tr,te,src,y,d,keys,rank,cfg=split(t)
        truth=pd.read_csv(CACHE/"cuts.csv",usecols=["stage_code"]).stage_code.to_numpy()[te]
        f=exp.tensors_for_fold(mu,tensor,tr,te,y,d,rank)
        for conditional in (False,True):
            x,v,state,_,_=exp.fit_shared(f,y,d,keys,conditional)
            b=[state[f"U{j}"] for j in (1,2,3)]
            src_core,tar_core=(multi_project(z.numpy(),b).reshape(len(z),-1).astype(float) for z in (f.s,f.t))
            a,c,_=exp.weighted_scale(src_core,tar_core,f.weights)
            copies={"learned_relative_map":(x,v),"identity_on_source":(np.column_stack((f.mu,a)),np.column_stack((f.target_mu,c)))}
            for name,coord in copies.items():
                pred,_=read_scores(*coord,y,d,keys,cfg)
                rows.append(dict(tool=t,conditional=conditional,map=name,
                            acc=100*accuracy_score(truth,pred),macro=100*f1_score(truth,pred,average="macro"),
                            **{f"drift_mode_{i+1}":float(np.linalg.norm(q@q.T-u@u.T,"fro")/np.sqrt(2*u.shape[1]))
                               for i,(q,u) in enumerate(zip(b,f.factors))}))
    table(rows,"原共享映射同基反事实.csv")


def rank_limits():
    mu,_,_=arrays()
    tensors=np.load(HERE/"features/orders.npy",mmap_mode="r")
    meta=pd.read_csv(CACHE/"cuts.csv")
    rows=[]
    for t in prior.TOOLS:
        tr,te,src,y,d,*_=split(t)
        for track,z in (("force",tensors[:,:3]),("seven",tensors)):
            dat=sensor_summary(mu,z)
            ref=reference(dat[tr],dat[te],d,y,src.wear.to_numpy())
            h=ref["ht"]
            order=np.argsort(h)
            yt=meta.stage_code.to_numpy()[te][order]
            pref=np.vstack((np.zeros(3,int),np.cumsum(np.eye(3,dtype=int)[yt],axis=0)))
            val=pref[:,0,None]-pref[:,1,None]+pref[None,:,1]+pref[-1,2]-pref[None,:,2]
            cut=np.r_[True,np.diff(h[order])>0,True]
            val[~(np.triu(np.ones_like(val,bool),1)&cut[:,None]&cut[None,:])]=-1
            a,b=np.unravel_index(val.argmax(),val.shape)
            rows.append(dict(held=t,track=track,oracle_only_accuracy=100*val[a,b]/len(te),
                             best_lower=a/len(te),best_upper=b/len(te),source_prior_low=ref["prior"][0],
                             source_prior_high=ref["prior"][1],wear_proxy_low=ref["proxy"][0],wear_proxy_high=ref["proxy"][1]))
    table(rows,"信号排序分界离线诊断.csv")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        data_gap()
        maps()
        rank_limits()
    print("Offline diagnostics complete.",flush=True)
