"""Check whether load-adjusted force spectra or independent sensors locate wear transitions."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import calibrate_decisions as classifier
import conditional_residual as residual
import independent_boundaries as ib
import transition_pairs as crossing
import wear_increments as inc
from ordinal import score_knots, sensor_summary
from run_curve import HERE, SEEDS, arrays, ce, exp, prior, split
from run_transition import paired_coordinates


def run(held,extra):
    name='conditional_multisensor' if extra else 'conditional_force';dest=HERE/name/f'C{held}';dest.mkdir(parents=True,exist_ok=True)
    paths=[HERE/k/f'C{held}' for k in ('paired','transition','increments')];generated,intermediate,previous=paths
    for p in paths:assert all(prior.sha(p/k)==v for k,v in classifier.load(p/'receipt.json')['outputs'].items())
    files=[Path(__file__),Path(residual.__file__),*[p/'receipt.json' for p in paths]];sig={str(f.relative_to(HERE.parent)):prior.sha(f) for f in files}
    if (dest/'receipt.json').exists():
        r=classifier.load(dest/'receipt.json');assert r['signature']==sig and all(prior.sha(dest/f)==v for f,v in r['outputs'].items());return
    _,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,_=arrays();all_orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r');orders=all_orders[:,:3]
    summary=sensor_summary(mu,orders);load,z=residual.raw_views(all_orders,mu,extra)
    halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');mean=halves.mean(1);diff=halves[:,0]-halves[:,1]
    setting=classifier.load(generated/'lock.json')['selected'];pair_gain=classifier.load(intermediate/'lock.json')['chosen'];prior_type,prior_gain=classifier.load(previous/'lock.json')['selected']
    config=classifier.load(ce.OLD/f'revised/force/C{held}/lock.json')['choice'];route=classifier.load(ce.OLD/f'safe/force/C{held}/lock.json')['selected']

    def measure(table,rows,kind):
        aux=summary if kind=='boundary_calibrated' else orders[:,:,-1,-1];ids=rows[exp.old.anonymous_order(mu[rows],aux[rows])]
        x,t,ref,bias=paired_coordinates(mu,legacy,orders,mean,diff,table,ids,keys,rank,cfg,config,setting,held,kind);idx=table.signal_row.to_numpy();labels=table.stage_code.to_numpy();w=table.wear.to_numpy()
        raw_a,raw_b=ib.observations(mu,mean,diff,table,ids,rank,setting[0]);views={'harmonics':(summary[idx],summary[ids]),'aligned':(x,t),'unregistered':(raw_a,raw_b)}
        grid=inc.geometry(len(ids))[0];base=np.zeros(len(grid))
        if prior_type=='consensus':base=np.median([inc.surfaces(a,b,ref,w)[1]['both'] for a,b in views.values()],axis=0)
        elif prior_type!='incumbent':
            family,model=prior_type.split('/');a,b=views[family];base=inc.surfaces(a,b,ref,w)[1][model]
        groups=ref['source_rows'];donors=np.empty((len(table),3*z.shape[1]))
        for part in groups:donors[part]=residual.residual_features(load[idx[part]],z[idx[part]],ref['hs'][part])
        target=residual.residual_features(load[ids],z[ids],ref['ht']);evidence=residual.evidence(donors,target,groups,labels,ref['ht'],grid)
        return ids,x,t,bias,ref,crossing.evidence(x,t,ref,labels),grid,base,evidence

    def classify(m,p,ref,signal,grid,base,data,options):
        h=ref['ht'];s=ib.scores(h,m,p,signal,pair_gain);i,j=grid.T;initial=s[i,0]+s[j,1]+prior_gain*base;values=np.sort(h);res=[]
        for key,gain in options:
            if key=='baseline' and not prior_gain:
                res.append(crossing.choose(ref,m,p,signal,pair_gain) if pair_gain else (p,score_knots(h,np.eye(3)[p])));continue
            objective=initial if key=='baseline' else initial+gain*data[key];k=grid[np.argmax(objective)];b=(values[k-1]+values[k])/2;res.append((np.digitize(h,b),b))
        return res

    options=[('baseline',0.)]+[(kind,gain) for gain in (.5,2.,8.) for kind in ('both','tree','linear')];accuracy=[]
    for donor in np.unique(d):
        table=src[src.tool==donor];val=src[src.tool!=donor].set_index('signal_row');ids,x,t,bias,*args=measure(table,val.index.to_numpy(),None)
        m,p=classifier.original(x,t,table.stage_code.to_numpy(),table.tool.to_numpy(),keys,cfg,bias);truth=val.loc[ids,'stage_code'].to_numpy();accuracy.append([100*np.mean(new==truth) for new,_ in classify(m,p,*args,options)])
    cv=np.stack(accuracy);objective=(cv.min(0)+cv.mean(0))/2;allowed=np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.);selected=allowed[np.argmax(objective[allowed])];alt=1+np.argmax(objective[1:])
    prior.dump(dest/'lock.json',dict(sources=np.unique(d).tolist(),extra_target_channels=4 if extra else 0,selected=options[selected],proposal=options[alt],choices=options,source_cv=cv.tolist(),signature=sig))
    ids,x,t,bias,*args=measure(src,np.random.default_rng(371093).permutation(te),route);restore=np.argsort(ids);h=args[0]['ht'];out=dict(test=te,h=h[restore]);changes={}
    with np.load(previous/'pred.npz') as baseline:
        for seed in ('real',*SEEDS):
            fake=None
            if seed!='real':
                with np.load(generated/f'features_{seed}.npz') as f:fake=f['anchor'],f['core']
            m,p=classifier.original(x,t,y,d,keys,cfg,bias,fake);(old,_),(new,b),(attempt,_)=classify(m,p,*args,[options[0],options[selected],options[alt]])
            np.testing.assert_array_equal(old[restore],baseline[f'full_{seed}']);out[f'full_{seed}']=new[restore];out[f'svm_{seed}']=old[restore];out[f'proposal_{seed}']=attempt[restore];changes[str(seed)]=int(np.sum(new!=old))
            if seed=='real':out['bounds']=b;out['landmark']=np.digitize(h,b)[restore]
    prior.dump(dest/'trace.json',dict(changed=changes,peak_knots={key:args[2][np.argmax(v)].tolist() for key,v in args[4].items()},generated_inputs={str(s):prior.sha(generated/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(dest/'pred.npz',**out)
    prior.dump(dest/'receipt.json',dict(signature=sig,outputs={f:prior.sha(dest/f) for f in ('lock.json','trace.json','pred.npz')}));print(name,held,options[selected],cv[:,[0,selected]].round(1).tolist(),changes,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('held',type=int,choices=prior.TOOLS);parser.add_argument('--extra',action='store_true');params=parser.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(params.held,params.extra)
