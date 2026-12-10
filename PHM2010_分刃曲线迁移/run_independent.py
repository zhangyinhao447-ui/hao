"""Retain the paired-Tucker SVM and GAN; add phase evidence computed before stage alignment."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import independent_boundaries as ib
import transition_pairs as tp
from run_transition import paired_coordinates
import calibrate_decisions as old
from run_curve import HERE,ce,exp,split,arrays,SEEDS,prior
from ordinal import sensor_summary,score_knots


def run(held):
    root=HERE/f'independent/C{held}';root.mkdir(parents=True,exist_ok=True);archive=HERE/f'paired/C{held}';last=HERE/f'transition/C{held}'
    for p in (archive,last):assert all(prior.sha(p/k)==v for k,v in old.load(p/'receipt.json')['outputs'].items())
    tr,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,_=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];summary=sensor_summary(mu,orders)
    setting=old.load(archive/'lock.json')['selected'];prior_strength=old.load(last/'lock.json')['chosen'];choice=old.load(ce.OLD/f'revised/force/C{held}/lock.json')['choice'];route=old.load(ce.OLD/f'safe/force/C{held}/lock.json')['selected']
    dependencies=[Path(__file__),Path(ib.__file__),Path(tp.__file__),archive/'receipt.json',last/'receipt.json'];sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in dependencies}
    if (root/'receipt.json').exists():
        r=old.load(root/'receipt.json');assert r['signature']==sig and all(prior.sha(root/k)==v for k,v in r['outputs'].items());return
    halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');mean=halves.mean(1);diff=halves[:,0]-halves[:,1]
    def canonical(ii,aux):return ii[exp.old.anonymous_order(mu[ii],aux[ii])]
    def measure(table,ids,route):
        x,v,ref,bias=paired_coordinates(mu,legacy,orders,mean,diff,table,ids,keys,rank,cfg,choice,setting,held,route);yy=table.stage_code.to_numpy()
        a,b=ib.observations(mu,mean,diff,table,ids,rank,setting[0]);fresh=ib.transitions(a,b,ref,yy)
        return x,v,ref,bias,tp.evidence(x,v,ref,yy),{k:ib.normalize(z) for k,z in fresh.items()}
    options=[('incumbent',0.,0.)]+[(k,a,b) for k in ('local','levels') for a,b in product((0.,.5,1.5,4.),repeat=2) if a or b]
    def predict(ref,m,p,old_signal,fresh,opts):
        h=ref['ht'];score=ib.scores(h,m,p,old_signal,prior_strength)
        incumbent,b=(tp.choose(ref,m,p,old_signal,prior_strength) if prior_strength else (p,score_knots(h,np.eye(3)[p])))
        if prior_strength:np.testing.assert_array_equal(ib.classify(h,score)[0],incumbent)
        return [(incumbent,b) if k=='incumbent' else ib.classify(h,score+np.array([a,bw])*fresh[k]) for k,a,bw in opts]
    cv=[]
    for k in np.unique(d):
        train=src[src.tool==k];val=src[src.tool!=k].set_index('signal_row');ids=canonical(val.index.to_numpy(),orders[:,:,-1,-1]);truth=val.loc[ids,'stage_code'].to_numpy();x,v,ref,bias,s,extra=measure(train,ids,None)
        m,p=old.original(x,v,train.stage_code.to_numpy(),train.tool.to_numpy(),keys,cfg,bias);pred=predict(ref,m,p,s,extra,options)
        cv.append([100*np.mean(q==truth) for q,_ in pred])
    cv=np.stack(cv);quality=.5*(cv.mean(0)+cv.min(0));allowed=np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.);ix=allowed[np.argmax(quality[allowed])];alt=1+int(np.argmax(quality[1:]))
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),source_scores=cv.tolist(),options=options,choice=options[ix],proposal=options[alt],old_strength=prior_strength,signature=sig));print('Locked independent boundary evidence',held,options[ix],cv[:,[0,ix]].round(2).tolist(),flush=True)
    scram=np.random.default_rng(31107).permutation(te);ids=canonical(scram,summary if route=='boundary_calibrated' else orders[:,:,-1,-1]);restore=np.argsort(ids);x,v,ref,bias,s,extra=measure(src,ids,route);out=dict(test=te,h=ref['ht'][restore]);changes={}
    with np.load(last/'pred.npz') as incumbent:
        for seed in ('real',*SEEDS):
            fake=None
            if seed!='real':
                with np.load(archive/f'features_{seed}.npz') as f:fake=f['anchor'],f['core']
            m,p=old.original(x,v,y,d,keys,cfg,bias,fake);(before,_),(full,b),(alternative,_)=predict(ref,m,p,s,extra,[options[0],options[ix],options[alt]])
            np.testing.assert_array_equal(before[restore],incumbent[f'full_{seed}']);out[f'full_{seed}']=full[restore];out[f'svm_{seed}']=before[restore];out[f'proposal_{seed}']=alternative[restore];changes[str(seed)]=int((before!=full).sum())
            if seed=='real':out['bounds']=b;out['landmark']=np.digitize(ref['ht'],b)[restore]
    prior.dump(root/'trace.json',dict(changed=changes,generated_inputs={str(s):prior.sha(archive/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(root/'pred.npz',**out)
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
