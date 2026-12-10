"""Run the six cutter folds and all three seeds. This entry point only opens source labels."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import importlib
import json
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from inputs import SETS, SEEDS, load_fold, ROOT, CACHE, sha, write

MODULES = {'LS_SOM':'som','RAHAN':'adversarial','FAADG':'adversarial','Cai_MFSAN':'cai','CDAGAN':'cdagan'}


def run(method, device, subsets, seeds, held_only):
    cfgfile=ROOT/'protocol.json'
    protocol=json.loads(cfgfile.read_text(encoding='utf8'))
    cfg=protocol[method]
    module=importlib.import_module(MODULES[method])
    files=[Path(__file__),ROOT/'inputs.py',cfgfile,Path(module.__file__)]
    if method!='LS_SOM':
        import torch
        import neural
        files.append(Path(neural.__file__))
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    signature={f.name:sha(f) for f in files}
    for name in subsets:
        manifest=json.loads((CACHE/f'{name}_views.json').read_text(encoding='utf8'))
        assert manifest['code']==sha(ROOT/'inputs.py')
        assert manifest['outputs'][cfg['view']]==sha(CACHE/f"{name}_{cfg['view']}.npy")
        for held in SETS[name]:
            if held_only and held not in held_only:
                continue
            for seed in seeds:
                out=ROOT/'results'/method/name/f'tool_{held}'/str(seed)
                out.mkdir(parents=True,exist_ok=True)
                pred=out/'prediction.npz'
                receipt=out/'fit.json'
                if receipt.exists():
                    rec=json.loads(receipt.read_text(encoding='utf8'))
                    assert rec['signature']==signature and rec['prediction_sha']==sha(pred)
                    continue
                x,y,d,t,ids,src_ids=load_fold(name,held,cfg['view'],seed)
                start=time.monotonic()
                kwargs={**cfg,'method':method}
                prob,info=module.fit(x,y,d,t,seed,kwargs,device)
                assert prob.shape==(len(t),3) and np.isfinite(prob).all() and prob.min()>=0
                np.testing.assert_allclose(prob.sum(1),1.,atol=1e-5,rtol=1e-5)
                order=np.argsort(ids)
                np.savez_compressed(pred,ids=ids[order],proba=prob[order],pred=prob[order].argmax(1))
                elapsed=round(time.monotonic()-start,2)
                write(receipt,dict(method=method,dataset=name,held=held,seed=seed,seconds=elapsed,
                    src_n=len(y),tgt_n=len(t),src_class_counts=np.bincount(y,minlength=3),
                    src_ids_sha=__import__('hashlib').sha256(np.sort(src_ids).astype('<i8').tobytes()).hexdigest(),
                    target_in_fit=cfg['target_fit'],view_sha=manifest['outputs'][cfg['view']],
                    signature=signature,prediction_sha=sha(pred),device=device,fit=info))
                print(method,name,held,seed,elapsed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=MODULES)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--sets',nargs='+',choices=SETS,default=list(SETS))
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--held',nargs='+',type=int)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        run(a.method,a.device,a.sets,a.seeds,a.held)
