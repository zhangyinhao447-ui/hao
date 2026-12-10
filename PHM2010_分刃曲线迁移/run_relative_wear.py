"""Apply the source-only calibration of relative wear to each frozen late-augmentation arm."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import calibrate_decisions as classifier
import relative_wear
from ordinal import sensor_summary
from run_curve import HERE, SEEDS, arrays, ce, exp, prior, split
from run_transition import paired_coordinates


def change_labels(h,p,estimate,radius):
    n=len(p);values=np.sort(h);cutoff=np.r_[-np.inf,(values[:-1]+values[1:])/2,np.inf];prior_at=np.array([(p<j).sum() for j in (1,2)])
    diff=estimate-prior_at;new=np.rint(prior_at+np.sign(diff)*np.maximum(abs(diff)-radius,0.)).astype(int)
    new=np.clip(new,40,n-40);new[1]=max(new[1],new[0]+40);new[0]=min(new[0],n-80);new[1]=min(new[1],n-40)
    bits=np.column_stack((p>=1,p>=2))
    for j in range(2):
        lower,upper=sorted((prior_at[j],new[j]));mask=(h>=cutoff[lower])&(h<cutoff[upper]);bits[mask,j]=h[mask]>=cutoff[new[j]]
    return bits.sum(1),cutoff[new]


def run(held):
    root=HERE/f'relative_wear/C{held}';root.mkdir(parents=True,exist_ok=True)
    previous=HERE/f'increments/C{held}';generated=HERE/f'paired/C{held}'
    for parent in (previous,generated):assert all(prior.sha(parent/k)==v for k,v in classifier.load(parent/'receipt.json')['outputs'].items())
    files=[Path(__file__),Path(relative_wear.__file__),previous/'receipt.json',generated/'receipt.json'];signature={str(f.relative_to(HERE.parent)):prior.sha(f) for f in files}
    if (root/'receipt.json').exists():
        stored=classifier.load(root/'receipt.json');assert signature==stored['signature'] and all(prior.sha(root/k)==v for k,v in stored['outputs'].items());return
    _,test,src,_,domain,keys,rank,cfg=split(held);mu,legacy,_=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3]
    obs=sensor_summary(mu,orders);halves=np.load(HERE/'features/paired_tensor.npy',mmap_mode='r');mean=halves.mean(1);diff=halves[:,0]-halves[:,1]
    tooth=np.load(HERE/'features/geometry.npy',mmap_mode='r').mean(1);setting=classifier.load(generated/'lock.json')['selected']
    configuration=classifier.load(ce.OLD/f'revised/force/C{held}/lock.json')['choice'];route=classifier.load(ce.OLD/f'safe/force/C{held}/lock.json')['selected']
    def measure(table,rows,kind):
        aux=obs if kind=='boundary_calibrated' else orders[:,:,-1,-1];ids=rows[exp.old.anonymous_order(mu[rows],aux[rows])]
        x,t,ref,_=paired_coordinates(mu,legacy,orders,mean,diff,table,ids,keys,rank,cfg,configuration,setting,held,kind);sr=table.signal_row.to_numpy();fits={}
        families={'load':(obs[sr],obs[ids]),'core':(x[:,3:],t[:,3:]),'tooth':(tooth[sr],tooth[ids])}
        for name,(sx,tx) in families.items():
            sources=[(sx[j],ref['hs'][j],table.iloc[j].wear.to_numpy(),table.iloc[j].stage_code.to_numpy()) for j in ref['source_rows']]
            fits.update({name+'/'+k:v for k,v in relative_wear.calibrate(sources,tx,ref['ht']).items()})
        fits['median']=np.median([fits[k+'/both'] for k in families],axis=0);return ids,ref['ht'],fits
    records=[]
    for k in sorted(np.unique(domain)):
        table=src[src.tool==k];val=src[src.tool!=k];ids,h,fits=measure(table,val.signal_row.to_numpy(),None)
        truth=np.array([(val.stage_code<j).sum() for j in (1,2)]);records.append((fits,truth))
    options=list(records[0][0]);errors=np.stack([[pred[k]-truth for k in options] for pred,truth in records]);risk=(np.mean(abs(errors),axis=0)+np.max(abs(errors),axis=0))/2
    choice=np.argmin(risk,axis=0);cols=np.arange(2);methods=[options[c] for c in choice];radius=np.median(abs(errors[:,choice,cols]),axis=0)
    prior.dump(root/'lock.json',dict(sources=np.unique(domain).tolist(),source_errors=errors.tolist(),candidates=options,chosen=methods,source_radius=radius.tolist(),signature=signature))
    ids,h,fits=measure(src,np.random.default_rng(32768).permutation(test),route);restore=np.argsort(ids);h=h[restore];peaks=np.array([fits[k][j] for j,k in enumerate(methods)])
    out=dict(test=test,h=h);changes={}
    with np.load(previous/'pred.npz') as base:
        np.testing.assert_allclose(h,base['h'],rtol=0,atol=1e-8)
        for seed in ('real',*SEEDS):
            p=base[f'full_{seed}'];v,b=change_labels(h,p,peaks,radius);proposal,_=change_labels(h,p,peaks,np.zeros(2));out[f'full_{seed}']=v;out[f'svm_{seed}']=p;out[f'proposal_{seed}']=proposal;changes[str(seed)]=int(np.sum(v!=p))
            if seed=='real':out['bounds']=b;out['landmark']=np.digitize(h,b)
    prior.dump(root/'trace.json',dict(changed=changes,peaks=peaks.tolist(),signal_estimates={k:v.tolist() for k,v in fits.items()},generated_inputs={str(s):prior.sha(generated/f'features_{s}.npz') for s in SEEDS}));np.savez_compressed(root/'pred.npz',**out)
    prior.dump(root/'receipt.json',dict(signature=signature,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}));print('Sensor relative-wear calibration',held,methods,'source radius',radius.round(2),'target estimate',peaks.round(2),changes,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('held',type=int,choices=prior.TOOLS)
    with threadpool_limits(limits=1):run(parser.parse_args().held)
