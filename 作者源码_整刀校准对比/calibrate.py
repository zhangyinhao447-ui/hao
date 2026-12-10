"""Insert file-level scores at the same interface of the locked complete-cutter decoder."""
import argparse
import contextlib
import hashlib
import json
import pickle
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from original_hi import ROOT,digest,dump
from unified import SEEDS

PREVIOUS=ROOT.parent/'跨刀磨损_近三年五法对比'
sys.path.insert(0,str(PREVIOUS))
import central_control
from central_control import primary, LockedModel

def load_model(dataset,held):
    parent=central_control.M2_REFERENCE
    if dataset=='M2':
        reference=parent/'expanded'/f'm2_{held}'
        model=LockedModel(held,reference)
        return model,model.views,model.groups,reference
    reference=parent/'reference'/f'phm_{held}'
    model=primary.incumbent.Incumbent(held)
    with np.load(primary.PHM/'engagement.npz') as e,np.load(primary.PHM/'phase_events.npz') as p:
        measured=e['responses']
        views={'entry_force':primary.engagement.views(measured,'force','levels'),
               'response_force':primary.engagement.views(measured,'force','difference'),'event_force':p['force']}
    waves=np.load(primary.PREPARED/'waves.npy',mmap_mode='r')
    groups=np.array([hashlib.sha256(w.tobytes()).hexdigest() for w in waves])
    return model,views,groups,reference

def key(train):
    return tuple(sorted(map(int,train.tool.unique())))

def prepare(dataset,held):
    model,views,groups,ref=load_model(dataset,held)
    dest=ROOT/'geometry'/dataset/str(held)
    dest.mkdir(parents=True,exist_ok=True)
    cache=dest/'source_geometry.pkl'
    if cache.exists() and cache.with_suffix('.json').exists():
        assert digest(cache)==json.loads(cache.with_suffix('.json').read_text())['sha256']
        return
    geometry={}
    tables=[model.src[model.src.tool==t] for t in sorted(model.src.tool.unique())]+[model.src]
    for table in tables:
        k=key(table)
        outer=len(k)==2
        ids=model.test if outer else model.src.loc[~model.src.tool.isin(k),'signal_row'].to_numpy()
        original_ids=np.random.default_rng(23961).permutation(ids) if outer else ids
        f=model.fold(table,original_ids,outer=outer)
        v=model.fold(table,np.random.default_rng(79231).permutation(ids),outer=outer)
        # Sorting uses physical signal evidence only; permutations must agree even on duplicate signals.
        # Identical recordings may trade positions on a tied sorting key.
        np.testing.assert_array_equal(groups[f.ids],groups[v.ids])
        for field in ('x','target','knots','wear_score','crossing'):
            np.testing.assert_array_equal(getattr(f,field),getattr(v,field))
        np.testing.assert_array_equal(f.ref['ht'],v.ref['ht'])
        obs=primary.observe(views,table,f)
        order=primary.scores(model,table,f,views['event_force'].mean(1))
        geometry[k]=(f,obs,order)
    with cache.open('wb') as stream:
        pickle.dump(geometry,stream,protocol=4)
    dump(cache.with_suffix('.json'),dict(sha256=digest(cache),code=digest(__file__),
         verified_permutations=[23961,79231],reference_sha=digest(ref/'predictions.npz')))
    print('Prepared geometry',dataset,held,flush=True)

def execute(dataset,held,which=None):
    model,views,groups,ref=load_model(dataset,held)
    path=ROOT/'geometry'/dataset/str(held)/'source_geometry.pkl'
    meta=json.loads(path.with_suffix('.json').read_text())
    assert digest(path)==meta['sha256'] and meta['reference_sha']==digest(ref/'predictions.npz')
    with path.open('rb') as stream:
        geo=pickle.load(stream)
    outer=geo[key(model.src)][0]
    restore=np.argsort(outer.ids)
    real_score=model.score
    expected=digest(ref/'predictions.npz')
    def cached_fold(table,ids,outer=False):
        z=geo[key(table)][0]
        np.testing.assert_array_equal(np.sort(z.ids),np.sort(ids))
        return z
    def cached_observe(v,table,f):
        assert f is geo[key(table)][0]
        return geo[key(table)][1]
    def cached_order(m,table,f,phase):
        assert f is geo[key(table)][0]
        return geo[key(table)][2]
    output=ROOT/'calibrated'/dataset/str(held)
    output.mkdir(parents=True,exist_ok=True)
    with patch.object(model,'fold',cached_fold),patch.object(primary,'observe',cached_observe),patch.object(primary,'scores',cached_order):
        if which in (None,'ours'):
            rules,lock=primary.fit_rules(model,views,groups)
            original=primary.readout(model,views,groups,rules,outer)
            with np.load(ref/'predictions.npz') as archive:
                for k in original:
                    np.testing.assert_array_equal(original[k],archive[k],err_msg=k)
            # Capture the proposal from the native *file classifier*, prior to all ordered decisions.
            native=primary.incumbent.classifier.original
            observed={}
            def record(*args,**kwargs):
                z,p=native(*args,**kwargs)
                observed['direct']=p.copy()
                return z,p
            for seed in SEEDS:
                with patch.object(primary.incumbent.classifier,'original',record):
                    real_score(model.src,outer,seed)
                original[f'direct_{seed}']=observed['direct'][restore]
            np.savez_compressed(output/'ours.npz',**original)
            dump(output/'ours.json',dict(identical_native_reference=expected,
                 predicted=digest(output/'ours.npz'),comparisons=len(original)-len(SEEDS)))
            print('Verified bitwise comparator',dataset,held,flush=True)
        if which=='ours':
            return
        for method in ([which] if which else ['Hi-MDTCN','CDAGAN']):
            for seed in SEEDS:
                base=ROOT/'unified'/method/dataset/f'held_{held}'/str(seed)
                lock=json.loads((base/'source_lock.json').read_text())
                epoch=lock['selected_epoch']
                logits={}
                for k,(f,_,_) in geo.items():
                    tag='outer' if len(k)==2 else 'from_'+str(k[0])+'_'+lock['normalization']
                    pth=base/(tag+'.npz')
                    assert digest(pth)==json.loads(pth.with_suffix('.json').read_text())['sha256']
                    with np.load(pth) as arr:
                        np.testing.assert_array_equal(np.sort(f.ids),arr['ids'])
                        z=arr[lock['head']+'_'+str(epoch)][np.searchsorted(arr['ids'],f.ids)].astype('float64')
                    logits[k]=(z,z.argmax(1))
                def baseline_score(table,f,requested_seed='real'):
                    k=key(table)
                    assert f is geo[k][0]
                    # Preserve every original ranking/calibration step after classifier.original().
                    # Suppress loading the incumbent GAN when substituting an external classifier.
                    with patch.object(primary.incumbent.classifier,'original',lambda *args,**kwargs:logits[k]):
                        return real_score(table,f,'real')
                with patch.object(model,'score',baseline_score):
                    rules,report=primary.fit_rules(model,views,groups)
                    # Scores and rules are specific to the current seed. The primary loop normally
                    # enumerates the three generator initializations; one inference here is enough.
                    with patch.object(primary.incumbent,'SEEDS',()):
                        out=primary.readout(model,views,groups,rules,outer)
                direct=logits[key(model.src)][1][restore]
                file=output/(method+'_'+str(seed)+'.npz')
                np.savez_compressed(file,ids=model.test,direct=direct,**{a[:-5]:b for a,b in out.items() if a.endswith('_real')})
                dump(file.with_suffix('.json'),dict(result=digest(file),source_lock=digest(base/'source_lock.json'),
                    shared_geometry=meta['sha256'],input_class_scores=digest(base/'outer.npz'),
                    stage_rules=report,decoder=digest(primary.__file__)))
                print('Calibrated',dataset,held,method,seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','ours','Hi-MDTCN','CDAGAN','all'])
    p.add_argument('dataset',choices=['M2','PHM'])
    p.add_argument('held',type=int)
    a=p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if a.mode=='prepare':
            prepare(a.dataset,a.held)
        else:
            execute(a.dataset,a.held,a.mode if a.mode!='all' else None)
