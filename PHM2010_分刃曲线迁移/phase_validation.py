"""Validate each proposed target segmentation on other measured cycles and other rank blocks."""
from functools import lru_cache
import numpy as np
from run_curve import exp
from transfer_fix import multi_project
from wear_increments import geometry


def descriptors(halves,mu,table,ids,rank,pulses):
    rows=table.signal_row.to_numpy();yy=table.stage_code.to_numpy();dd=table.tool.to_numpy();ix=np.r_[rows,ids];avg=halves.mean(1)
    f=exp.tensors_for_fold(mu,avg,rows,ids,yy,dd,rank);q=[np.asarray(u) for u in f.factors];means=np.concatenate((f.s.numpy(),f.t.numpy()))
    delta=(halves[ix,0]-halves[ix,1]).copy();delta[:,:,-1]*=f.preprocess['relative_scale'][None,:,None];delta/=f.preprocess['channel_scale'][None,:,None,None]
    cores=np.stack([multi_project(means+sign*.5*delta,q).reshape(len(ix),-1) for sign in (1,-1)],axis=1)
    raw=pulses[ix].reshape(len(ix),2,3,6,6,8).mean(-1);raw=raw.reshape(len(ix),2,-1)
    return {'core':cores,'tooth':raw}


@lru_cache(maxsize=6)
def matrices(n,mode):
    knots=geometry(n)[0];u=((np.arange(63)+.5)/63)[None,:];l,hi=(knots/n).T;l=l[:,None];hi=hi[:,None]
    a=np.clip(u/l,0,1);b=np.clip((u-l)/(hi-l),0,1);c=np.clip((u-hi)/(1-hi),0,1)
    if mode=='curved':a=np.log1p(4*a)/np.log(5.);c=c*(.30+.70*c)
    if mode=='responsive':a=a*(1.4-.4*a);c=np.expm1(c)/np.expm1(1.)
    design=np.stack((np.ones_like(a),a,b,c),axis=2);views=[]
    for group in (0,1):
        keep=(np.arange(63)//2)%2==group;A=design[:,keep];B=design[:,~keep];G=A.transpose(0,2,1)@A
        estimator=np.linalg.solve(G+np.diag([.004,.06,.06,.06])[None],A.transpose(0,2,1));views.append((keep,estimator,B,B.transpose(0,2,1)@B))
    return views


def pack(x,h):
    order=np.argsort(h,kind='stable');a=x[order].reshape(63,5,2,-1).mean(1)
    centers=a.mean(1);lo,md,hi=np.quantile(centers,[.1,.5,.9],axis=0);noise=np.median(abs(a[:,0]-a[:,1]),axis=0)
    sd=np.maximum.reduce((hi-lo,2*noise,np.full(len(noise),1e-5)));return np.clip((a-md)/sd,-6,6)


def evaluate(x,h,mode):
    v=pack(x,h);error=0.
    for keep,estimator,B,gram in matrices(len(h),mode):
        for first in (0,1):
            # Train on one measured view and alternating rank blocks; evaluate on
            # the other view of disjoint blocks from this same unlabelled cutter.
            left=v[keep,first];right=v[~keep,1-first];coef=estimator@left;xy=B.transpose(0,2,1)@right
            loss=np.sum(right*right,axis=0)[None,:]-2*np.sum(coef*xy,axis=1)+np.sum(coef*(gram@coef),axis=1)
            error=error+np.maximum(loss,0)/len(right)
    error=error/4;lo,mid,hi=np.quantile(error,[.1,.5,.9],axis=0);merit=(mid-error)/np.maximum(hi-lo,.002)
    return np.clip(merit,-8,8)


def estimate(views,src,ref):
    nc=len(src);n=len(ref['ht']);knots=geometry(n)[0];out={};rel={}
    for family,x in views.items():
        for mode in ('linear','curved','responsive'):
            scores=[]
            for idx in ref['source_rows']:
                yy=src.stage_code.to_numpy()[idx];actual=np.array([(yy<j).sum() for j in (1,2)]);dist=np.sum(abs(knots-actual),axis=1);merit=evaluate(x[idx],ref['hs'][idx],mode)
                gold=merit[dist==dist.min()].mean(0);scores.append(gold-np.quantile(merit,.65,axis=0))
            low=np.min(scores,axis=0);ids=np.argsort(low,kind='stable')[-min(24,len(low)):];w=np.exp(np.clip((low[ids]-low[ids].max())/.45,-15,0));w/=w.sum()
            m=evaluate(x[nc:],ref['ht'],mode)[:,ids]@w;lo,md,hi=np.quantile(m,[.1,.5,.9]);out[family+'/'+mode]=(m-md)/max(hi-lo,.08);rel[family+'/'+mode]=float(np.median(low[ids]))
    q=np.array(list(rel.values()));w=np.exp(np.clip((q-q.max())/.45,-15,0));out['ensemble']=np.average(np.stack(list(out.values())),axis=0,weights=w)
    return out,rel
