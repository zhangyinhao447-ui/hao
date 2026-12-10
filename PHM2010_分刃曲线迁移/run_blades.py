"""Extend whole-tool pair increments with real per-flute optical increment supervision."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import blade_increments as blade
import independent_boundaries as ib
import transition_pairs as tp
import wear_increments as inc
from run_transition import paired_coordinates
import calibrate_decisions as old
from run_curve import HERE,CACHE,ce,exp,split,arrays,SEEDS,prior
from ordinal import sensor_summary,score_knots


def run(held):
    root=HERE/f'blade_rates/C{held}';root.mkdir(parents=True,exist_ok=True);archive=HERE/f'paired/C{held}';changes=HERE/f'transition/C{held}';last=HERE/f'increments/C{held}'
    for p in (archive,changes,last):assert all(prior.sha(p/k)==v for k,v in old.load(p/'receipt.json')['outputs'].items())
    sources=(Path(__file__),Path(blade.__file__),Path(ib.__file__),Path(tp.__file__),Path(inc.__file__),archive/'receipt.json',changes/'receipt.json',last/'receipt.json');sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in sources}
    if (root/'receipt.json').exists():
        r=old.load(root/'receipt.json');assert r['signature']==sig and all(prior.sha(root/k)==v for k,v in r['outputs'].items());return
    tr,te,src,y,d,keys,rank,cfg=split(held);flutes=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True);src=pd.concat((src,flutes),axis=1)
    mu,legacy,_=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];ss=sensor_summary(mu,orders);raw=np.load(HERE/'features/pulses.npy',mmap_mode='r');halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');avg=halves.mean(1);diff=halves[:,0]-halves[:,1]
    setting=old.load(archive/'lock.json')['selected'];first_weight=old.load(changes/'lock.json')['chosen'];opt0,inc_weight=old.load(last/'lock.json')['selected'];choice=old.load(ce.OLD/f'revised/force/C{held}/lock.json')['choice'];route=old.load(ce.OLD/f'safe/force/C{held}/lock.json')['selected']
    def canonical(rows,aux):return rows[exp.old.anonymous_order(mu[rows],aux[rows])]
    def measure(table,ids,route):
        x,v,ref,bias=paired_coordinates(mu,legacy,orders,avg,diff,table,ids,keys,rank,cfg,choice,setting,held,route);yy=table.stage_code.to_numpy();idx=table.signal_row.to_numpy();wb=table.wear.to_numpy()
        a,b=ib.observations(mu,avg,diff,table,ids,rank,setting[0]);prepared=dict(aligned=(x,v),unregistered=(a,b),harmonics=(ss[idx],ss[ids]));knots,extra,matching=blade.estimates(raw,table,ids,a,b,ref)
        if opt0=='consensus':opt=np.median([inc.surfaces(i,j,ref,wb)[1]['both'] for i,j in prepared.values()],axis=0)
        elif opt0=='incumbent':opt=np.zeros(len(knots))
        else:
            name,k=opt0.split('/');i,j=prepared[name];opt=inc.surfaces(i,j,ref,wb)[1][k]
        return x,v,ref,bias,tp.evidence(x,v,ref,yy),knots,opt,extra,matching
    def evaluate(ref,m,p,s,knots,opt,extra,choices):
        h=ref['ht'];base=ib.scores(h,m,p,s,first_weight);l,r=knots.T;obj=base[l,0]+base[r,1]+inc_weight*opt;hh=np.sort(h);pred=[]
        for k,w in choices:
            if k=='incumbent' and not inc_weight:
                pred.append(tp.choose(ref,m,p,s,first_weight) if first_weight else (p,score_knots(h,np.eye(3)[p])));continue
            u=obj if k=='incumbent' else obj+w*extra[k];j=np.argmax(u);pair=knots[j];b=(hh[pair-1]+hh[pair])/2;pred.append((np.digitize(h,b),b))
        return pred
    opts=[('incumbent',0.)]+[(k,z) for z in (.3,1.,3.) for k in ('consensus','tooth','joint')];cv=[]
    for k in np.unique(d):
        table=src[src.tool==k];val=src[src.tool!=k].set_index('signal_row');ids=canonical(val.index.to_numpy(),orders[:,:,-1,-1]);truth=val.loc[ids,'stage_code'].to_numpy();x,v,ref,bias,s,knots,opt,extra,_=measure(table,ids,None)
        m,p=old.original(x,v,table.stage_code.to_numpy(),table.tool.to_numpy(),keys,cfg,bias);cv.append([100*np.mean(z==truth) for z,_ in evaluate(ref,m,p,s,knots,opt,extra,opts)])
    cv=np.stack(cv);q=.5*(cv.min(0)+cv.mean(0));allowed=np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.);ix=allowed[np.argmax(q[allowed])];alt=1+int(np.argmax(q[1:]));prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),source_validation=cv.tolist(),choices=opts,selected=opts[ix],proposal=opts[alt],signature=sig));print('Locked optical blade increments',held,opts[ix],cv[:,[0,ix]].round(2).tolist(),flush=True)
    shuffled=np.random.default_rng(3923).permutation(te);ids=canonical(shuffled,ss if route=='boundary_calibrated' else orders[:,:,-1,-1]);restore=np.argsort(ids);x,v,ref,bias,s,knots,opt,extra,matches=measure(src,ids,route);out=dict(test=te,h=ref['ht'][restore]);updated={}
    with np.load(last/'pred.npz') as incumbent:
        for seed in ('real',*SEEDS):
            fake=None
            if seed!='real':
                with np.load(archive/f'features_{seed}.npz') as f:fake=f['anchor'],f['core']
            m,p=old.original(x,v,y,d,keys,cfg,bias,fake);(before,_),(pred,b),(proposal,_)=evaluate(ref,m,p,s,knots,opt,extra,[opts[0],opts[ix],opts[alt]])
            np.testing.assert_array_equal(before[restore],incumbent[f'full_{seed}']);out[f'full_{seed}']=pred[restore];out[f'svm_{seed}']=before[restore];out[f'proposal_{seed}']=proposal[restore];updated[str(seed)]=int((before!=pred).sum())
            if seed=='real':out['bounds']=b;out['landmark']=np.digitize(ref['ht'],b)[restore]
    prior.dump(root/'trace.json',dict(changed=updated,source_permutations=matches,generated_inputs={str(s):prior.sha(archive/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(root/'pred.npz',**out)
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
