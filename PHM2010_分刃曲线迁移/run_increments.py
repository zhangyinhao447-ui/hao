"""Extend the validated pair classifier with source optical wear increments on the same pairs."""
import argparse
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import independent_boundaries as ib
import transition_pairs as tp
import wear_increments as inc
from run_transition import paired_coordinates
import calibrate_decisions as old
from run_curve import HERE,ce,exp,split,arrays,SEEDS,prior
from ordinal import sensor_summary,score_knots


def run(held):
    root=HERE/f'increments/C{held}';root.mkdir(parents=True,exist_ok=True);archive=HERE/f'paired/C{held}';last=HERE/f'transition/C{held}';tr,te,src,y,d,keys,rank,cfg=split(held)
    for parent in (last,archive):assert all(prior.sha(parent/k)==v for k,v in old.load(parent/'receipt.json')['outputs'].items())
    deps=(Path(__file__),Path(inc.__file__),Path(ib.__file__),Path(tp.__file__),archive/'receipt.json',last/'receipt.json');sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in deps}
    if (root/'receipt.json').is_file():
        r=old.load(root/'receipt.json');assert r['signature']==sig and all(prior.sha(root/k)==v for k,v in r['outputs'].items());return
    mu,legacy,_=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];ss=sensor_summary(mu,orders);setting=old.load(archive/'lock.json')['selected'];prior_strength=old.load(last/'lock.json')['chosen']
    choice=old.load(ce.OLD/f'revised/force/C{held}/lock.json')['choice'];route=old.load(ce.OLD/f'safe/force/C{held}/lock.json')['selected'];halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');wav=halves.mean(1);diff=halves[:,0]-halves[:,1]
    def canonical(rows,aux):return rows[exp.old.anonymous_order(mu[rows],aux[rows])]
    def measure(table,ids,route):
        x,v,ref,bias=paired_coordinates(mu,legacy,orders,wav,diff,table,ids,keys,rank,cfg,choice,setting,held,route);idx=table.signal_row.to_numpy();yy=table.stage_code.to_numpy();w=table.wear.to_numpy()
        before,t=ib.observations(mu,wav,diff,table,ids,rank,setting[0]);sims={}
        for name,a,b in (('aligned',x,v),('unregistered',before,t),('harmonics',ss[idx],ss[ids])):
            knots,models=inc.surfaces(a,b,ref,w);sims.update({name+'/'+k:z for k,z in models.items()})
        sims['consensus']=np.median(np.stack([sims[k+'/both'] for k in ('aligned','unregistered','harmonics')]),axis=0)
        return x,v,ref,bias,tp.evidence(x,v,ref,yy),knots,sims
    def evaluate(ref,m,p,s,knots,models,choices):
        h=ref['ht'];score=ib.scores(h,m,p,s,prior_strength);baseline=(tp.choose(ref,m,p,s,prior_strength) if prior_strength else (p,score_knots(h,np.eye(3)[p])))
        return [baseline if k=='incumbent' else inc.select(h,score,knots,models[k],amount) for k,amount in choices]
    cv=[]
    for k in np.unique(d):
        table=src[src.tool==k];test=src[src.tool!=k].set_index('signal_row');ids=canonical(test.index.to_numpy(),orders[:,:,-1,-1]);truth=test.loc[ids,'stage_code'].to_numpy();x,v,ref,bias,s,knots,models=measure(table,ids,None)
        opts=[('incumbent',0.)]+[(k,a) for a in (.3,1.,3.) for k in ('consensus','aligned/both','unregistered/both','harmonics/both')];m,p=old.original(x,v,table.stage_code.to_numpy(),table.tool.to_numpy(),keys,cfg,bias)
        cv.append([100*np.mean(pp==truth) for pp,_ in evaluate(ref,m,p,s,knots,models,opts)])
    cv=np.stack(cv);objective=.5*(cv.min(0)+cv.mean(0));allowed=np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.);chosen=allowed[np.argmax(objective[allowed])];alt=1+int(np.argmax(objective[1:]))
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),source_accuracy=cv.tolist(),options=opts,selected=opts[chosen],proposal=opts[alt],signature=sig));print('Real optical pair-increment source calibration',held,opts[chosen],cv[:,[0,chosen]].round(2).tolist(),flush=True)
    shuffled=np.random.default_rng(1321).permutation(te);ids=canonical(shuffled,ss if route=='boundary_calibrated' else orders[:,:,-1,-1]);restore=np.argsort(ids);x,v,ref,bias,s,knots,models=measure(src,ids,route);out=dict(test=te,h=ref['ht'][restore]);changes={}
    with np.load(last/'pred.npz') as baseline:
        for seed in ('real',*SEEDS):
            fake=None
            if seed!='real':
                with np.load(archive/f'features_{seed}.npz') as f:fake=f['anchor'],f['core']
            m,p=old.original(x,v,y,d,keys,cfg,bias,fake);(before,_),(pred,b),(proposal,_)=evaluate(ref,m,p,s,knots,models,[opts[0],opts[chosen],opts[alt]])
            np.testing.assert_array_equal(before[restore],baseline[f'full_{seed}']);out[f'full_{seed}']=pred[restore];out[f'svm_{seed}']=before[restore];out[f'proposal_{seed}']=proposal[restore];changes[str(seed)]=int((pred!=before).sum())
            if seed=='real':out['bounds']=b;out['landmark']=np.digitize(ref['ht'],b)[restore]
    prior.dump(root/'trace.json',dict(changed=changes,generated_inputs={str(s):prior.sha(archive/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(root/'pred.npz',**out)
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
