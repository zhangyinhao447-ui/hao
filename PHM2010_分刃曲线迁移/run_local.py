"""Class-discriminative local response tensor with unknown target stage prevalences."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits
import run_curve as base
import local_responses as lr
import stage_tensor as st
from run_curve import HERE,PREVIOUS,CACHE,ce,arrays,prior,exp,four,split,metrics
from ordinal import reference,sensor_summary
from transfer_fix import coordinates


def remove_nuisance(x,v,y,d):
    ds=np.unique(d)
    if len(ds)<2:return x,v
    q=np.stack([[x[(d==i)&(y==k),3:].mean(0) for k in range(3)] for i in ds])
    within=q.mean(0);w,_,_=np.linalg.svd((within[1:]-within[0]).T,full_matrices=False)
    diff=q[0]-q[1];diff-=(diff@w)@w.T
    u,s,_=np.linalg.svd(diff.T,full_matrices=False);u=u[:,s>1e-6]
    def apply(a):
        z=a[:,3:];return np.column_stack((a[:,:3],z-.8*(z@u)@u.T))
    return apply(x),apply(v)


def alignments(x,v,y,d,h):
    x,v=remove_nuisance(x,v,y,d);ds=np.unique(d);means=np.stack([np.mean([x[(d==i)&(y==k)].mean(0) for i in ds],axis=0) for k in range(3)])
    residual=x-means[y];cov=residual.T@residual/len(x);cov=.65*cov+.35*np.diag(np.diag(cov))+.18*np.eye(x.shape[1]);inv=np.linalg.inv(cov)
    phase=np.array([np.mean([np.mean(y[d==i]==k) for i in ds]) for k in range(3)])
    shift=np.zeros(x.shape[1]);limit=np.maximum(np.quantile(x,.90,axis=0)-np.quantile(x,.1,axis=0),.1)
    for _ in range(14):
        dist=v[:,None]-shift-means[None];loss=np.einsum('nki,ij,nkj->nk',dist,inv,dist)/np.sqrt(x.shape[1]);p=softmax(-.5*loss+np.log(phase),axis=1)
        # Monotone cumulative probabilities set the order only. Their prevalence remains free.
        iso=IsotonicRegression(increasing=False,out_of_bounds='clip');c0=iso.fit_transform(h,p[:,0]);c1=iso.fit_transform(h,p[:,:2].sum(1));c1=np.maximum(c0,c1)
        p=.55*p+.45*np.column_stack((c0,c1-c0,1-c1));phase=(p.sum(0)+1)/(len(p)+3)
        step=np.clip((v-p@means).mean(0),-limit,limit);shift=.5*shift+.5*step
    yield 'shared',x,v,phase
    yield 'shift',x+shift,v,phase
    moved=x.copy();counts=[]
    for k in range(3):
        pick=p[:,k]>.65;counts.append(int(pick.sum()))
        add=shift
        if np.sum(pick)>=8:
            goal=np.average(v[pick],weights=p[pick,k],axis=0)
            add=.5*shift+.5*np.clip(goal-means[k],-limit,limit)
        moved[y==k]+=add
    yield 'conditional',moved,v,phase


def run(held):
    root=HERE/f'local/C{held}';root.mkdir(parents=True,exist_ok=True);tr,te,src,y,d,keys,rank,cfg=split(held)
    fl=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True);src=pd.concat((src,fl),axis=1)
    mu,legacy,waves=arrays();order=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];summary=sensor_summary(mu,order);bank=np.load(HERE/'features/local_responses.npy',mmap_mode='r')
    files=[Path(__file__),Path(lr.__file__),Path(st.__file__),Path(base.__file__),HERE/'features/responses.json',PREVIOUS/f'results/C{held}/fold.json'];sig={str(p.relative_to(HERE.parent)):prior.sha(p) for p in files}
    if (root/'receipt.json').exists():
        rec=json.loads((root/'receipt.json').read_text(encoding='utf8'));assert sig==rec['signature'] and all(prior.sha(root/k)==v for k,v in rec['outputs'].items());return
    def anon(ids):return ids[exp.old.anonymous_order(mu[ids],summary[ids])]
    def encode(train,idx):
        ids=train.signal_row.to_numpy();ys=train.stage_code.to_numpy();ds=train.tool.to_numpy();ten,sel=lr.select(bank,legacy,ids,ys,ds)
        ref=reference(summary[ids],summary[idx],ds,ys,train.wear.to_numpy());f=coordinates(mu,ten,ids,idx,ys,ds,rank,0.)
        x,v,drift=st.coordinates(f,train);return list(alignments(x,v,ys,ds,ref['ht'])),sel,ref,drift
    records=[]
    for donor in np.unique(d):
        train=src[src.tool==donor];target=src[src.tool!=donor].set_index('signal_row');ids=anon(target.index.to_numpy());truth=target.loc[ids,'stage_code'].to_numpy();ys=train.stage_code.to_numpy();ds=train.tool.to_numpy()
        positions,*_=encode(train,ids)
        for mode,x,v,_ in positions:
            nn,_=four.local.fractions(x,v,ys,ds)
            for C in (1.,10.):
                for gamma in (.25,1.):
                    s=exp.readout(x,v,ys,[keys[0],(C,gamma)])
                    for w in sorted(set((.1,.3,.5,cfg['weight']))):
                        logits=exp.fuse(s,w);plain,guard=four.decision_pair(logits,four.measured_side(logits,nn,cfg))
                        for use_guard,pred in ((False,plain),(True,guard)):
                            m=metrics(truth,pred);records.append(dict(donor=int(donor),mode=mode,C=C,gamma=gamma,weight=w,guard=use_guard,acc=m['acc'],macro=m['macro']))
    tab=pd.DataFrame(records);tab.to_csv(root/'source_grid.csv',index=False);cols=['mode','C','gamma','weight','guard'];group=tab.groupby(cols,sort=False).agg(accuracy=('acc','mean'),worst=('acc','min'),macro=('macro','mean')).reset_index()
    best=group.sort_values(['accuracy','worst','macro'],ascending=False,kind='stable').iloc[0];mode=str(best['mode']);w=float(best.weight);newkeys=[keys[0],(float(best.C),float(best.gamma))];use_guard=bool(best.guard)
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),mode=mode,weight=w,svm=newkeys,rank=rank,guard=use_guard,source_accuracy=float(best.accuracy),source_worst=float(best.worst),signature=sig));print('Local force tensor locked',held,mode,w,round(best.accuracy,2),flush=True)
    ids=anon(te);restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],te);candidates,sel,ref,drift=encode(src,ids)
    native=[z for z in candidates if z[0]=='shared'][0];_,x,v,phase=next(z for z in candidates if z[0]==mode)
    nn,_=four.local.fractions(x,v,y,d);score=exp.fuse(exp.readout(x,v,y,newkeys),w);side=four.measured_side(score,nn,cfg)
    def decisions(s):return four.decision_pair(s,side)[int(use_guard)]
    out=dict(test=te,full_real=decisions(score)[restore],svm_real=score.argmax(1)[restore],before=exp.fuse(exp.readout(native[1],native[2],y,newkeys),w).argmax(1)[restore]);prior.dump(root/'trace.json',dict(descriptors=sel,domain_mixture=phase.tolist(),subspace_drift=drift,source_only_cutters=np.unique(d).tolist()))
    banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves))
    with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
        for k in ('left','right','donor','wear','time_fraction','wear_fraction'):
            np.testing.assert_array_equal(np.concatenate([g[k] for g in banks[1]]),plan[k])
    for seed in SEEDS:
        a,c,sp,step,log=prior.head.train_source_generation(x,y,newkeys,*banks,seed);margin,_=four.augmented_scores(x,v,y,newkeys,w,a,c);s=four.votes(margin);out[f'full_{seed}']=decisions(s)[restore];out[f'svm_{seed}']=s.argmax(1)[restore]
        np.savez_compressed(root/f'features_{seed}.npz',anchor=a,core=c,spectrum=sp,step=step);prior.dump(root/f'train_{seed}.json',log);print('Matched late pairs',held,seed,len(c),flush=True)
    np.savez_compressed(root/'pred.npz',**out);outputs=['lock.json','source_grid.csv','trace.json','pred.npz',*[f'features_{s}.npz' for s in SEEDS],*[f'train_{s}.json' for s in SEEDS]];prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in outputs}))


SEEDS=base.SEEDS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);args=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(args.held)
