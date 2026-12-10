"""Adjust only the frozen classifier's stage decisions using force-trajectory dynamics."""
import argparse
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import calibrate_decisions as old
import stage_dynamics as dyn
from run_curve import HERE,ce,exp,split,arrays,SEEDS,prior
from ordinal import sensor_summary,score_knots


def run(held):
    root=HERE/f'dynamics/C{held}';root.mkdir(parents=True,exist_ok=True)
    tr,te,src,y,d,keys,rank,cfg=split(held);mu,legacy,_=arrays();orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3];summary=sensor_summary(mu,orders)
    previous=ce.OLD/f'safe/force/C{held}';first=ce.OLD/f'revised/force/C{held}';choice=old.load(first/'lock.json')['choice'];route=old.load(previous/'lock.json')['selected'];tensor={'legacy':legacy,'orders':orders}[choice['view']]
    replay=HERE/f'ordinal_guard/C{held}';rec=old.load(replay/'receipt.json');assert all(prior.sha(replay/k)==v for k,v in rec['outputs'].items());assert old.load(previous/'receipt.json')['sha256']==prior.sha(previous/'pred.npz')
    files=(Path(__file__),Path(dyn.__file__),Path(old.__file__),replay/'receipt.json',previous/'receipt.json',HERE/'features/contact.json',HERE/'features/modulation.json')
    sig={str(p.relative_to(HERE.parent)):prior.sha(p) for p in files}
    if (root/'receipt.json').is_file():
        r=old.load(root/'receipt.json');assert r['signature']==sig and all(prior.sha(root/k)==v for k,v in r['outputs'].items());return
    with np.load(HERE/'features/contact.npz') as f:contact=np.column_stack([f['joint'],f['noise_joint']])
    mod=np.load(HERE/'features/modulation.npy').mean(1);views=dict(spectrum=summary,contact=contact,modulation=mod)
    def emit(table,ids,ref):
        idx=table.signal_row.to_numpy();domain=table.tool.to_numpy();out={}
        for name,view in views.items():
            sources=np.empty((len(idx),8*view.shape[1]))
            for t in np.unique(domain):
                j=np.flatnonzero(domain==t);sources[j]=dyn.features(view[idx[j]],ref['hs'][j])
            target=dyn.features(view[ids],ref['ht'])
            out[name]=dyn.evidence(sources,target,table.stage_code.to_numpy(),domain)
        out['all']=np.mean(list(out.values()),axis=0);return out
    strengths=(.33,1.,3.);candidates=[('incumbent',0.)]+[(k,g) for g in strengths for k in ('all','spectrum','contact','modulation')]
    # Frozen before test inference: penalize a correction that only helps one source.
    cv=[]
    for t in np.unique(d):
        train=src[src.tool==t];target=src[src.tool!=t].set_index('signal_row');idx=target.index.to_numpy();ids=idx[exp.old.anonymous_order(mu[idx],orders[idx,:,-1,-1])];truth=target.loc[ids,'stage_code'].to_numpy()
        x,v,ref,_,bias=old.primary(mu,tensor,orders,train.signal_row.to_numpy(),ids,train,keys,rank,cfg,choice)
        z,p=old.original(x,v,train.stage_code.to_numpy(),train.tool.to_numpy(),keys,cfg,bias);models=emit(train,ids,ref)
        cv.append([100*np.mean(dyn.decide(ref['ht'],z,p,models.get(k),g)==truth) for k,g in candidates])
    cv=np.stack(cv);utility=(cv.min(0)+cv.mean(0))/2;proposed=1+int(np.argmax(utility[1:]));accepted=np.flatnonzero((cv-cv[:,[0]]).min(0)>=-1.);pick=accepted[np.argmax(utility[accepted])]
    prior.dump(root/'lock.json',dict(sources=np.unique(d).tolist(),chosen=candidates[pick],proposal=candidates[proposed],source_accuracy=cv.tolist(),candidates=candidates,rank=rank,signature=sig));print('Local speed source calibration',held,candidates[pick],cv[:,pick].round(2),flush=True)
    scrambled=np.random.default_rng(95311).permutation(te)
    if route=='boundary_calibrated':
        ids=scrambled[exp.old.anonymous_order(mu[scrambled],summary[scrambled])];e=np.asarray(old.load(ce.OLD/f'consensus/force/C{held}/source_lock.json')['signed_cv_errors']);x,v,ref,_,bias=old.backup(mu,tensor,orders,tr,ids,src,keys,rank,cfg,choice,e)
    else:
        ids=scrambled[exp.old.anonymous_order(mu[scrambled],orders[scrambled,:,-1,-1])];x,v,ref,_,bias=old.primary(mu,tensor,orders,tr,ids,src,keys,rank,cfg,choice,route=='anchored')
    restore=np.argsort(ids);np.testing.assert_array_equal(ids[restore],te);h=ref['ht'];models=emit(src,ids,ref);out=dict(test=te,h=h[restore]);trace={}
    with np.load(previous/'pred.npz') as baseline:
        for s in ('real',*SEEDS):
            fake=None
            if s!='real':
                with np.load(replay/f'features_{s}.npz') as f:fake=f['anchor'],f['core']
            z,p=old.original(x,v,y,d,keys,cfg,bias,fake);np.testing.assert_array_equal(p[restore],baseline[f'full_{s}'])
            k,g=candidates[pick];pp=dyn.decide(h,z,p,models.get(k),g);k,g=candidates[proposed];alternative=dyn.decide(h,z,p,models[k],g)
            out[f'full_{s}']=pp[restore];out[f'svm_{s}']=p[restore];out[f'proposal_{s}']=alternative[restore];trace[str(s)]=int((pp!=p).sum())
            if s=='real':
                b=score_knots(h,np.eye(3)[pp]);out['bounds']=b;out['landmark']=np.digitize(h,b)[restore]
    prior.dump(root/'trace.json',dict(changed=trace,generated_inputs={str(s):prior.sha(replay/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(root/'pred.npz',**out);prior.dump(root/'receipt.json',dict(signature=sig,outputs={k:prior.sha(root/k) for k in ('lock.json','trace.json','pred.npz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=prior.TOOLS);arg=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):run(arg.held)
