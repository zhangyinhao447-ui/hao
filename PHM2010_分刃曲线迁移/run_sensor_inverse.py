"""Cross-validate a physical wear-to-sensor forward model within each source fold."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import calibrate_decisions as classifier
import independent_boundaries as ib
import inverse_response as inverse
import phase_validation as phase
import transition_pairs as crossing
import wear_increments as increments
from ordinal import score_knots, sensor_summary
from run_curve import HERE, SEEDS, arrays, ce, exp, prior, split
from run_transition import paired_coordinates


def run(held):
    root=HERE/f'sensor_inverse/C{held}';root.mkdir(parents=True,exist_ok=True)
    generated, transition, previous = [HERE/m/f'C{held}' for m in ('paired','transition','increments')]
    for folder in (generated,transition,previous):
        assert all(prior.sha(folder / f)==v for f,v in classifier.load(folder/'receipt.json')['outputs'].items())
    dependencies=[Path(__file__),Path(inverse.__file__),Path(phase.__file__),*[p/'receipt.json' for p in (generated,transition,previous)]]
    signature={str(f.relative_to(HERE.parent)):prior.sha(f) for f in dependencies}
    if (root/'receipt.json').exists():
        stored=classifier.load(root/'receipt.json');assert signature==stored['signature'] and all(prior.sha(root/f)==v for f,v in stored['outputs'].items());return
    _,test,src,labels,domain,keys,rank,cfg=split(held);mu,legacy,_=arrays()
    orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];harmonics=sensor_summary(mu,orders)
    halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');wave=halves.mean(1);scatter=halves[:,0]-halves[:,1]
    pulses=np.load(HERE/'features/pulses.npy',mmap_mode='r')
    setting=classifier.load(generated/'lock.json')['selected'];pair_gain=classifier.load(transition/'lock.json')['chosen']
    previous_name,previous_gain=classifier.load(previous/'lock.json')['selected']
    choice=classifier.load(ce.OLD/f'revised/force/C{held}/lock.json')['choice'];route=classifier.load(ce.OLD/f'safe/force/C{held}/lock.json')['selected']

    def surfaces(table,cuts,outer_route):
        aux=harmonics if outer_route=='boundary_calibrated' else orders[:,:,-1,-1]
        ids=cuts[exp.old.anonymous_order(mu[cuts],aux[cuts])]
        x,v,ref,bias=paired_coordinates(mu,legacy,orders,wave,scatter,table,ids,keys,rank,cfg,choice,setting,held,outer_route)
        sr=table.signal_row.to_numpy();w=table.wear.to_numpy();a,t=ib.observations(mu,wave,scatter,table,ids,rank,setting[0])
        families={'harmonics':(harmonics[sr],harmonics[ids]),'aligned':(x,v),'unregistered':(a,t)}
        knots=increments.geometry(len(ids))[0];prior_score=np.zeros(len(knots))
        if previous_name=='consensus':prior_score=np.median([increments.surfaces(i,j,ref,w)[1]['both'] for i,j in families.values()],axis=0)
        elif previous_name!='incumbent':
            family,method=previous_name.split('/');i,j=families[family];prior_score=increments.surfaces(i,j,ref,w)[1][method]
        measured=phase.descriptors(halves,mu,table,ids,rank,pulses);evidence={}
        for name,z in measured.items():
            parts=inverse.likelihood(table,z[:len(table)],z[len(table):],ref['ht']);evidence.update({name+'/'+k:s for k,s in parts.items()})
        evidence['shared']=np.mean([evidence[k+'/both'] for k in measured],axis=0)
        return ids,x,v,ref,bias,crossing.evidence(x,v,ref,table.stage_code.to_numpy()),knots,prior_score,evidence

    def decode(ref,m,p,cross,knots,prior_evidence,extra,choices):
        h=ref['ht'];level=ib.scores(h,m,p,cross,pair_gain);i,j=knots.T;prior_obj=level[i,0]+level[j,1]+previous_gain*prior_evidence;order=np.sort(h);outputs=[]
        for k,g in choices:
            if k=='incumbent' and not previous_gain:
                outputs.append(crossing.choose(ref,m,p,cross,pair_gain) if pair_gain else (p,score_knots(h,np.eye(3)[p])));continue
            total=prior_obj if k=='incumbent' else prior_obj+g*extra[k];u=knots[np.argmax(total)];b=(order[u-1]+order[u])/2
            outputs.append((np.digitize(h,b),b))
        return outputs

    options=[('incumbent',0.)]+[(f,g) for g in (.5,2.,8.) for f in ('shared','core/curvature','tooth/curvature')]
    validation=[]
    for k in sorted(np.unique(domain)):
        train=src[src.tool==k];valid=src[src.tool!=k].set_index('signal_row')
        ids,x,v,ref,bias,*evidence=surfaces(train,valid.index.to_numpy(),None);m,p=classifier.original(x,v,train.stage_code.to_numpy(),train.tool.to_numpy(),keys,cfg,bias)
        truth=valid.loc[ids,'stage_code'].to_numpy();validation.append([100*np.mean(out==truth) for out,_ in decode(ref,m,p,*evidence,options)])
    val=np.stack(validation);merit=.5*(val.mean(0)+val.min(0));okay=np.flatnonzero((val-val[:,[0]]).min(0)>=-1.);best=okay[np.argmax(merit[okay])];alt=1+np.argmax(merit[1:])
    prior.dump(root/'lock.json',dict(sources=np.unique(domain).tolist(),chosen=options[best],candidates=options,source_accuracy=val.tolist(),proposal=options[alt],signature=signature))
    ids,x,v,ref,bias,*ev=surfaces(src,np.random.default_rng(23564).permutation(test),route);restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],test)
    out=dict(test=test,h=ref['ht'][restore]);changes={}
    with np.load(previous/'pred.npz') as archived:
        for seed in ('real',*SEEDS):
            fake=None
            if seed!='real':
                with np.load(generated/f'features_{seed}.npz') as f:fake=f['anchor'],f['core']
            m,p=classifier.original(x,v,labels,domain,keys,cfg,bias,fake);(base,_),(new,b),(trial,_)=decode(ref,m,p,*ev,[options[0],options[best],options[alt]])
            np.testing.assert_array_equal(archived[f'full_{seed}'],base[restore]);out[f'full_{seed}']=new[restore];out[f'svm_{seed}']=base[restore];out[f'proposal_{seed}']=trial[restore];changes[str(seed)]=int(np.sum(new!=base))
            if seed=='real':out['bounds']=b;out['landmark']=np.digitize(ref['ht'],b)[restore]
    knots=ev[1];extra=ev[-1];prior.dump(root/'trace.json',dict(changed=changes,target_fit_knots={k:knots[np.argmax(s)].tolist() for k,s in extra.items()},generated_inputs={str(s):prior.sha(generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(root/'pred.npz',**out);prior.dump(root/'receipt.json',dict(signature=signature,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))
    print('Forward sensor calibration',held,options[best],val[:,[0,best]].round(2).tolist(),changes,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('held',type=int,choices=prior.TOOLS);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(parser.parse_args().held)
