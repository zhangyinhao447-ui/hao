"""Reproducible pairwise margins from the original two Gaussian-kernel SVMs."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "阶段约束张量迁移_八轮实验"
sys.path.insert(0, str(PREV))
import shared_transfer as exp
import late_generation as gen
from shared_transfer import old
from run_augmentation import verified

OUT = HERE/"results"
STAGES = ("早期","中期","晚期")
PAIRS = ((0,1),(0,2),(1,2))


def metrics(y,p):
    cm=np.bincount(3*y+p,minlength=9).reshape(3,3)
    hit=cm.diagonal()
    f1=2*hit/np.maximum(cm.sum(0)+cm.sum(1),1)
    rec=hit/np.maximum(cm.sum(1),1)
    return dict(acc=100*hit.sum()/len(y),macro=100*f1.mean(),early=100*rec[0],middle=100*rec[1],
                late=100*rec[2],late_f1=100*f1[2],early_mid=int(cm[0,1]),mid_early=int(cm[1,0]),
                late_mid=int(cm[2,1]),mid_late=int(cm[1,2]))


def margins(source,target,y,weights,keys,real_count=None):
    real_count = len(y) if real_count is None else real_count
    raw, scales, calibration = [],[],[]
    for cols,(c,g) in zip((slice(None,3),slice(3,None)),keys):
        x=np.ascontiguousarray(source[:,cols], dtype=float)
        v=np.ascontiguousarray(target[:,cols],dtype=float)
        norm=(x*x).sum(1)
        dist=old.base.distances(x,x,norm)
        np.fill_diagonal(dist,0)
        k=np.exp(-g/x.shape[1]*dist)
        svc=SVC(kernel="precomputed",C=c,decision_function_shape="ovo",cache_size=180).fit(k,y,sample_weight=weights)
        train=svc.decision_function(k)
        test=svc.decision_function(np.exp(-g/x.shape[1]*old.base.distances(v,x,norm)))
        def median_scale(n):
            return [max(1e-4,np.median(abs(train[:n,j][np.isin(y[:n],pair)]))) for j,pair in enumerate(PAIRS)]
        raw.append(test)
        scales.append(median_scale(len(y)))
        calibration.append(median_scale(real_count))
    return SimpleNamespace(raw=np.stack(raw),scale=np.array(scales)[:,None,:],measured_scale=np.array(calibration)[:,None,:])


def votes(pair):
    a,b,c=np.moveaxis(pair,-1,0)
    return np.stack(((a+b)/2,(c-a)/2,(-b-c)/2),axis=-1)


def predict(real,aug,w,rule):
    # Both SVM heads share one source-selected fusion weight. Keep the real calibration units.
    r=exp.fuse(real.raw/real.scale,w)
    a=exp.fuse(aug.raw/real.scale,w)
    result=votes(a).argmax(1)
    nonlate=result!=2
    gap=r[:,0] if rule=="binary" else np.diff(votes(r)[:,[1,0]],axis=1)[:,0]
    result[nonlate]=(gap[nonlate]<0).astype(int)
    return result


def sample_weights(y,domain,power,fake_domain=()):
    base=old.base.weights(pd.DataFrame(dict(label=y,rpm=domain)))**power
    base*=len(y)/base.sum()
    if len(fake_domain)==0:
        return base
    fake=np.zeros(len(fake_domain))
    for donor in np.unique(domain):
        cell=(domain==donor)&(y==2)
        mask=fake_domain==donor
        before=base[cell].sum()
        value=before/(cell.sum()+mask.sum())
        base[cell]=value
        fake[mask]=value
        np.testing.assert_allclose(base[cell].sum()+fake[mask].sum(),before)
    return np.r_[base,fake]


def polar(a):
    u,_,vt=np.linalg.svd(a,full_matrices=False)
    return u@vt


def anchored_coordinates(f,state,fraction):
    """Preserve signs/permutations of Tucker modes and interpolate inside orthonormal bases."""
    device_factors=[]
    saved={**f.preprocess}
    for j,b in enumerate(f.factors,1):
        e=state[f"U{j}"].astype(float)
        m=state[f"M{j}"].astype(float)
        idx,col=linear_sum_assignment(-np.abs(b.T@e))
        order=idx[np.argsort(col)]
        b=b[:,order]*np.where(np.sum(b[:,order]*e,axis=0)<0,-1.,1.)
        u=e if fraction==1 else polar((1-fraction)*b+fraction*e)
        m=m if fraction==1 else polar((1-fraction)*np.eye(len(m))+fraction*m)
        saved[f"U{j}"], saved[f"M{j}"]=u,m
        device_factors.append((m.T@u,u))
    def encoded(raw,source):
        z=raw.numpy().astype(float)
        for j,(a,b) in enumerate(device_factors,1):
            z=exp.mode_product(z,(a if source else b).T,j)
        return z.reshape(len(z),-1)
    sc,tc,cs=exp.weighted_scale(encoded(f.s,True),encoded(f.t,False),f.weights)
    saved.update(core_center=cs.mean_,core_scale=cs.scale_)
    return np.column_stack((f.mu,sc)),np.column_stack((f.target_mu,tc)),saved


def mean_offset(x,v,y,trace):
    r=trace[-1]
    return old.bounded_conditional_shift(x[:,:3],y,np.ones(len(y)),v[:,:3],np.asarray(r["ids"],dtype=int),
                    np.asarray(r["labels"],dtype=int),np.asarray(r["confidence"]),.25)


def write_table(rows,name):
    pd.DataFrame(rows).to_csv(HERE/name,index=False,encoding="utf-8-sig",float_format="%.10g")
