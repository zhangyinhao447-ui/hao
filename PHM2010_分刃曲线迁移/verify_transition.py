"""Retrain the source GAN with masked target metadata and a different test-input order."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import calibrate_decisions as old
import transition_pairs as tp
import independent_boundaries as ib
import wear_increments as inc
import blade_increments as blade
from run_transition import paired_coordinates
from run_curve import HERE,CACHE,PREVIOUS,ce,split,arrays,exp,prior,SEEDS
from ordinal import sensor_summary


def check(held):
    out=HERE/'verification';out.mkdir(exist_ok=True);archive=HERE/f'paired/C{held}';second=HERE/f'transition/C{held}';stored=old.load(second/'lock.json');setting=old.load(archive/'lock.json')['selected'];strength=stored['chosen']
    index=pd.read_csv(CACHE/'cuts.csv',usecols=['signal_row','tool']);hidden=index.tool.to_numpy()==held;read=pd.read_csv;protected={'stage_code','wear','run','flute_1','flute_2','flute_3'};files_read=[]
    def censored(path,*args,**kwargs):
        data=read(path,*args,**kwargs)
        if isinstance(path,(str,Path)) and Path(path).resolve()==(CACHE/'cuts.csv').resolve():
            assert len(data)==len(hidden)
            for k in protected.intersection(data.columns):
                data.loc[hidden,k]=np.nan
                assert data.loc[hidden,k].isna().all()
            files_read.append(sorted(protected.intersection(data.columns)))
        return data
    with patch.object(pd,'read_csv',censored):
        tr,te,src,y,d,keys,rank,cfg=split(held);src=src.astype({'run':int,'stage_code':int});y=src.stage_code.to_numpy();assert not src.isna().any().any();np.testing.assert_array_equal(te,np.flatnonzero(hidden));mu,legacy,waves=arrays()
        order=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];ss=sensor_summary(mu,order);choice=old.load(ce.OLD/f'revised/force/C{held}/lock.json')['choice'];route=old.load(ce.OLD/f'safe/force/C{held}/lock.json')['selected']
        shuffled=np.random.default_rng(846197).permutation(te);aux=ss if route=='boundary_calibrated' else order[:,:,-1,-1];ids=shuffled[exp.old.anonymous_order(mu[shuffled],aux[shuffled])];restore=np.argsort(ids)
        halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');x,v,ref,bias=paired_coordinates(mu,legacy,order,halves.mean(1),halves[:,0]-halves[:,1],src,ids,keys,rank,cfg,choice,setting,held,route);ev=tp.evidence(x,v,ref,y)
        model3=HERE/f'increments/C{held}';model4=HERE/f'blade_rates/C{held}';m3,w3=old.load(model3/'lock.json')['selected'];m4,w4=old.load(model4/'lock.json')['selected']
        a,t=ib.observations(mu,halves.mean(1),halves[:,0]-halves[:,1],src,ids,rank,setting[0]);w=src.wear.to_numpy();views=dict(aligned=(x,v),unregistered=(a,t),harmonics=(ss[tr],ss[ids]));s3=np.zeros(len(inc.geometry(len(ids))[0]))
        if m3=='consensus':s3=np.median([inc.surfaces(xs,xt,ref,w)[1]['both'] for xs,xt in views.values()],axis=0)
        elif m3!='incumbent':
            name,code=m3.split('/');xs,xt=views[name];s3=inc.surfaces(xs,xt,ref,w)[1][code]
        optical=pd.read_csv(CACHE/'cuts.csv',usecols=['flute_1','flute_2','flute_3']).iloc[tr].reset_index(drop=True);labeled=pd.concat((src,optical),axis=1);assert not labeled.isna().any().any()
        knot,s4,_=blade.estimates(np.load(HERE/'features/pulses.npy',mmap_mode='r'),labeled,ids,a,t,ref)
        banks=prior.banks_for(src,x,held,prior.source_coordinates(src,waves));checks={}
        with np.load(PREVIOUS/f'results/C{held}/plan.npz') as plan:
            for k in ('left','right','donor','wear','time_fraction','wear_fraction'):np.testing.assert_array_equal(np.concatenate([b[k] for b in banks[1]]),plan[k])
        with np.load(archive/'pred.npz') as first,np.load(second/'pred.npz') as final,np.load(model3/'pred.npz') as third,np.load(model4/'pred.npz') as fourth:
            for seed in ('real',*SEEDS):
                fake=None;size=0
                if seed!='real':
                    anchor,core,spec,step,_=prior.head.train_source_generation(x,y,keys,*banks,seed);fake=(anchor,core);size=len(core)
                    with np.load(archive/f'features_{seed}.npz') as orig:
                        for k,z in (('anchor',anchor),('core',core),('spectrum',spec),('step',step)):np.testing.assert_array_equal(z,orig[k])
                m,p=old.original(x,v,y,d,keys,cfg,bias,fake);np.testing.assert_array_equal(p[restore],first[f'full_{seed}']);q=p if strength==0 else tp.choose(ref,m,p,ev,strength)[0];np.testing.assert_array_equal(q[restore],final[f'full_{seed}'])
                h=ref['ht'];base=ib.scores(h,m,p,ev,strength);q3=q if not w3 else inc.select(h,base,knot,s3,w3)[0];np.testing.assert_array_equal(q3[restore],third[f'full_{seed}'])
                if w4:
                    lead,tail=knot.T;j=np.argmax(base[lead,0]+base[tail,1]+w3*s3+w4*s4[m4]);hh=np.sort(h);b=(hh[knot[j]-1]+hh[knot[j]])/2;q4=np.digitize(h,b)
                else:q4=q3
                np.testing.assert_array_equal(q4[restore],fourth[f'full_{seed}'])
                checks[str(seed)]=dict(records=len(q),regenerated_late=size,identical=True)
    assert files_read and any(set(c)=={'stage_code','wear','run'} for c in files_read)
    prior.dump(out/f'C{held}.json',dict(code=prior.sha(Path(__file__)),paired=prior.sha(archive/'pred.npz'),transition=prior.sha(second/'pred.npz'),increments=prior.sha(model3/'pred.npz'),blade_rates=prior.sha(model4/'pred.npz'),seed=846197,read_target_labels=False,target_supervision_columns_masked=files_read,ground_truth_used_for_scoring=False,checks=checks));print('Verified all prediction arrays in four models, regenerated late features and masked test metadata:',held,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):check(a.held)
