"""Test a target's candidate boundaries by predicting a separate measured rotation subset."""
import argparse
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import phase_validation as phase
import independent_boundaries as ib
import wear_increments as inc
import transition_pairs as tp
import calibrate_decisions as old
from run_transition import paired_coordinates
from run_curve import HERE,ce,exp,split,arrays,SEEDS,prior
from ordinal import sensor_summary,score_knots


def run(held):
    root=HERE/f'phase_validation/C{held}';root.mkdir(parents=True,exist_ok=True);archive=HERE/f'paired/C{held}';old_stage=HERE/f'transition/C{held}';last=HERE/f'increments/C{held}';tr,te,src,y,d,keys,rank,cfg=split(held)
    deps=(Path(__file__),Path(phase.__file__),Path(ib.__file__),Path(tp.__file__),Path(inc.__file__),last/'receipt.json',old_stage/'receipt.json',archive/'receipt.json');sig={str(k.relative_to(HERE.parent)):prior.sha(k) for k in deps}
    for p in (last,archive,old_stage):assert all(prior.sha(p/k)==v for k,v in old.load(p/'receipt.json')['outputs'].items())
    if (root/'receipt.json').exists():
        r=old.load(root/'receipt.json');assert r['signature']==sig and all(prior.sha(root/k)==v for k,v in r['outputs'].items());return
    mu,legacy,_=arrays();order=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];ss=sensor_summary(mu,order);halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');pulses=np.load(HERE/'features/pulses.npy',mmap_mode='r');avg=halves.mean(1);diff=halves[:,0]-halves[:,1]
    choice=old.load(ce.OLD/f'revised/force/C{held}/lock.json')['choice'];route=old.load(ce.OLD/f'safe/force/C{held}/lock.json')['selected'];setting=old.load(archive/'lock.json')['selected'];old_gain=old.load(old_stage/'lock.json')['chosen'];name,gain=old.load(last/'lock.json')['selected']
    options=[('incumbent',0.)]+[(k,a) for a in (.4,1.5,5.) for k in ('ensemble','core/curved','tooth/curved')]
    def canonical(rows,ax):return rows[exp.old.anonymous_order(mu[rows],ax[rows])]
    def measure(table,ids,route):
        x,v,ref,bias=paired_coordinates(mu,legacy,order,avg,diff,table,ids,keys,rank,cfg,choice,setting,held,route);rows=table.signal_row.to_numpy();yy=table.stage_code.to_numpy();wear=table.wear.to_numpy()
        a,t=ib.observations(mu,avg,diff,table,ids,rank,setting[0]);z=dict(harmonics=(ss[rows],ss[ids]),aligned=(x,v),unregistered=(a,t));knots=inc.geometry(len(ids))[0];parent=np.zeros(len(knots))
        if name=='consensus':parent=np.median([inc.surfaces(l,r,ref,wear)[1]['both'] for l,r in z.values()],axis=0)
        elif name!='incumbent':
            k,m=name.split('/');l,r=z[k];parent=inc.surfaces(l,r,ref,wear)[1][m]
        views=phase.descriptors(halves,mu,table,ids,rank,pulses);extra,reliability=phase.estimate(views,table,ref)
        return x,v,ref,bias,tp.evidence(x,v,ref,yy),knots,parent,extra,reliability
    def decode(m,p,ref,signal,knots,parent,extra,options):
        h=ref['ht'];base=ib.scores(h,m,p,signal,old_gain);left,right=knots.T;score=base[left,0]+base[right,1]+gain*parent;hh=np.sort(h);result=[]
        for k,a in options:
            if k=='incumbent' and not gain:
                result.append(tp.choose(ref,m,p,signal,old_gain) if old_gain else (p,score_knots(h,np.eye(3)[p])));continue
            obj=score if k=='incumbent' else score+a*extra[k];q=knots[np.argmax(obj)];b=(hh[q-1]+hh[q])/2;result.append((np.digitize(h,b),b))
        return result
    cv=[]
    for k in np.unique(d):
        table=src[src.tool==k];val=src[src.tool!=k].set_index('signal_row');ids=canonical(val.index.to_numpy(),order[:,:,-1,-1]);truth=val.loc[ids,'stage_code'].to_numpy();x,v,ref,bias,s,knots,par,extra,_=measure(table,ids,None)
        m,p=old.original(x,v,table.stage_code.to_numpy(),table.tool.to_numpy(),keys,cfg,bias);cv.append([100*(pred==truth).mean() for pred,_ in decode(m,p,ref,s,knots,par,extra,options)])
    cv=np.stack(cv);value=.5*(cv.min(0)+cv.mean(0));good=np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.);ix=good[np.argmax(value[good])];proposal=1+int(np.argmax(value[1:]));prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),candidates=options,source_accuracy=cv.tolist(),chosen=options[ix],proposal=options[proposal],signature=sig));print('Locked cross-cycle fit',held,options[ix],cv[:,[0,ix]].round(2).tolist(),flush=True)
    rnd=np.random.default_rng(40071).permutation(te);ids=canonical(rnd,ss if route=='boundary_calibrated' else order[:,:,-1,-1]);restore=np.argsort(ids);x,v,ref,bias,s,knots,par,extra,reliability=measure(src,ids,route);out=dict(test=te,h=ref['ht'][restore]);modified={}
    with np.load(last/'pred.npz') as baseline:
        for seed in ('real',*SEEDS):
            fake=None
            if seed!='real':
                with np.load(archive/f'features_{seed}.npz') as f:fake=f['anchor'],f['core']
            m,p=old.original(x,v,y,d,keys,cfg,bias,fake);(before,_),(pred,b),(alt,_)=decode(m,p,ref,s,knots,par,extra,[options[0],options[ix],options[proposal]])
            np.testing.assert_array_equal(before[restore],baseline[f'full_{seed}']);out[f'full_{seed}']=pred[restore];out[f'svm_{seed}']=before[restore];out[f'proposal_{seed}']=alt[restore];modified[str(seed)]=int((before!=pred).sum())
            if seed=='real':out['bounds']=b;out['landmark']=np.digitize(ref['ht'],b)[restore]
    prior.dump(root/'trace.json',dict(changed=modified,reliability=reliability,target_only_fit_knots={k:knots[np.argmax(v)].tolist() for k,v in extra.items()},generated_inputs={str(s):prior.sha(archive/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(root/'pred.npz',**out)
    prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(a.held)
