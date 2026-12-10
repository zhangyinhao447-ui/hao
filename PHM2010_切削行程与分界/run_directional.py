"""Displace validation towards a query using its unlabelled signal descriptors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import directional_validation as directional
from incumbent import HERE,SEEDS,Incumbent
from local_risk import predict
from observations import digest
from run_localization import GROUPS
from run_paths import features
from run_travel import export


def run(held,scramble=41809,verify=False):
    model=Incumbent(held)
    src=model.src
    path=HERE/'directional'/f'C{held}'
    path.mkdir(parents=True,exist_ok=True)
    parent=[HERE/k/f'C{held}' for k in ('histories','resolution')]
    for folder in parent:
        receipt=json.loads((folder/'receipt.json').read_text(encoding='utf8'))
        assert all(digest(folder/k)==v for k,v in receipt['outputs'].items())
    files=[Path(__file__),HERE/'directional_validation.py',HERE/'local_risk.py',HERE/'history_calibration.py',
           HERE/'incumbent.py',HERE/'run_paths.py',HERE/'engagement.json',HERE/'cross_spectra.json',HERE/'observations.json',
           model.generated/'receipt.json',model.previous/'receipt.json',*[v/'receipt.json' for v in parent]]
    signature={str(f.relative_to(HERE.parent)):digest(f) for f in files}
    ready=path/'receipt.json'
    if ready.exists():
        checkpoint=json.loads(ready.read_text(encoding='utf8'))
        assert checkpoint['signature']==signature and all(digest(path/k)==v for k,v in checkpoint['outputs'].items())
        if not verify:
            return
    fold=model.fold(src,np.random.default_rng(scramble).permutation(model.test),outer=True)
    restore=np.argsort(fold.ids)
    np.testing.assert_array_equal(fold.ids[restore],model.test)
    features_by_view=features()
    bank=directional.fit(features_by_view,src,fold)
    def descriptor(k,v):
        return dict(key=list(k),extrapolation=v['outside'].tolist(),reciprocal=v['between'].tolist(),support=v['support'])
    lock=dict(source_tools=sorted(map(int,src.tool.unique())),source_rows=src.signal_row.to_list(),signature=signature,
              losses=[descriptor(k,v) for k,v in bank.items()],validation_uses_unlabelled_target_geometry=True)
    if verify:
        assert json.dumps(lock,sort_keys=True)==json.dumps(json.loads((path/'lock.json').read_text(encoding='utf8')),sort_keys=True)
    else:
        export(path,'lock.json',lock)
    ids=np.argsort(restore)
    out=dict(test=model.test,h=fold.ref['ht'][restore])
    trace={}
    with np.load(model.previous/'pred.npz') as old,np.load(parent[0]/'predictions.npz') as center,np.load(parent[1]/'predictions.npz') as extended:
        for s in ('real',*SEEDS):
            base,_,score=model.score(src,fold,s)
            np.testing.assert_array_equal(base[restore],old[f'full_{s}'])
            out[f'baseline_{s}']=base[restore]
            for name,views in GROUPS.items():
                reference=(center[f'central_phase_full_{s}'] if name in ('center','central_phase') else extended[f'entry_risk_average_{s}'])[ids]
                prior=np.mean(reference[:,None]<np.array([1,2])[None,:],axis=0)
                subset={k:v for k,v in bank.items() if k[0] in views}
                for variant in ('tail','smooth','pooled'):
                    adjusted,details=directional.decide(subset,prior,variant)
                    p=reference if not details['gain'] else predict(reference,fold,score,adjusted)
                    out[f'{name}_{variant}_{s}']=p[restore]
                    if s=='real':
                        trace[name+'/'+variant]=details
    if verify:
        with np.load(path/'predictions.npz') as old:
            assert set(old.files)==set(out)
            for k,v in out.items():
                np.testing.assert_array_equal(v,old[k])
        return
    export(path,'curves.json',dict(support_and_weights=trace,generated={str(s):digest(model.generated/f'features_{s}.npz') for s in SEEDS}))
    np.savez_compressed(path/'predictions.npz',**out)
    export(path,'receipt.json',dict(signature=signature,outputs={k:digest(path/k) for k in ('lock.json','curves.json','predictions.npz')}))
    print('Sealed directional source validation',held,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('held',type=int,choices=(1,4,6))
    a=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        run(a.held)
