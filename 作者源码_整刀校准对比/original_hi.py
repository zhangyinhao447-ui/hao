"""Evaluate published checkpoints on raw PHM and rerun each upstream training entry."""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
UP = ROOT / 'upstream/Hi-MDTCN'
RAW = ROOT.parent / '数据集/PHM10/data/train'
DEST = ROOT / 'original/Hi-MDTCN'
FOLD = {6:'classify-C1C4-C6-T1', 1:'classify-C4C6-C1-T2', 4:'classify-C1C6-C4-T3'}

def digest(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()

def dump(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist()),encoding='utf8')
    os.replace(tmp,path)

def upstream(held):
    path = UP/FOLD[held]/'train.py'
    spec = importlib.util.spec_from_file_location('original_hi_'+str(held),path)
    m = importlib.util.module_from_spec(spec)
    # Read the reviewed Python source directly. The repository also tracks historical .pyc files.
    exec(compile(path.read_text(encoding='utf-8-sig'),str(path),'exec'),m.__dict__)
    return m

def prepare():
    DEST.mkdir(parents=True,exist_ok=True)
    for held in FOLD:
        m = upstream(held)
        ds = m.PHM2010Dataset(RAW,[held])
        path = DEST/f'c{held}.npy'
        if path.is_file() and path.with_suffix('.json').is_file():
            assert digest(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
            continue
        tmp = path.with_suffix('.part.npy')
        cache = np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(len(ds),50,7,1000))
        for i in range(len(ds)):
            item,label = ds[i]
            assert label.item()==int(i>=50)+int(i>=175) and torch.isfinite(item).all()
            cache[i] = item.numpy()
            if (i+1)%80==0:
                print('original preprocessing',held,i+1,flush=True)
        cache.flush()
        del cache
        os.replace(tmp,path)
        dump(path.with_suffix('.json'),dict(sha256=digest(path),inputs=len(ds),upstream_script=digest(UP/FOLD[held]/'train.py')))

class Cached(torch.utils.data.Dataset):
    def __init__(self, base, set_ids):
        self.x = [np.load(DEST/f'c{h}.npy', mmap_mode='r') for h in set_ids]
        self.n = sum(map(len,self.x))
    def __len__(self):
        return self.n
    def __getitem__(self,i):
        for x in self.x:
            if i<len(x):
                return torch.from_numpy(x[i].copy()),torch.tensor(int(i>=50)+int(i>=175))
            i -= len(x)
        raise IndexError(i)

def evaluate(m,held,weight,save):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = m.HierarchicalTCNClassifier().to(device).eval()
    net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    lo = torch.utils.data.DataLoader(Cached(RAW,[held]),batch_size=12)
    preds,labels=[],[]
    with torch.inference_mode():
        for xb,yb in lo:
            preds.append(net(xb.to(device)).cpu().numpy())
            labels.extend(yb.tolist())
    logits = np.concatenate(preds)
    hard = logits.argmax(1)
    np.savez_compressed(save.with_suffix('.npz'),cut=np.arange(1,316),truth=labels,logits=logits,hard=hard)
    dump(save.with_suffix('.json'),dict(held=held,weights=digest(weight),accuracy=accuracy_score(labels,hard),
        macro_f1=f1_score(labels,hard,average='macro'),confusion=confusion_matrix(labels,hard).tolist()))
    print(save, accuracy_score(labels,hard),flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['checkpoint','fresh'])
    mode=p.parse_args().mode
    torch.set_num_threads(1)
    prepare()
    for held in FOLD:
        m=upstream(held)
        out=DEST/f'c{held}'
        out.mkdir(exist_ok=True)
        # Verify that the cache is also identical to the loaders in the other folds.
        for h in FOLD:
            real=m.PHM2010Dataset(RAW,[h])
            cached=Cached(RAW,[h])
            for i in (0,151,314):
                np.testing.assert_array_equal(real[i][0].numpy(),cached[i][0].numpy())
        if mode=='checkpoint':
            evaluate(m,held,UP/FOLD[held]/'best_model.pth',out/'published_checkpoint')
            continue
        if not (out/'fresh.json').exists():
            old_argv=sys.argv[:]
            cwd=Path.cwd()
            try:
                m.PHM2010Dataset=Cached
                sys.argv=[str(UP/FOLD[held]/'train.py'),'--base_path',str(RAW),'--num_workers','0']
                os.chdir(out)
                with (out/'training.log').open('w',encoding='utf8',buffering=1) as log, contextlib.redirect_stdout(log):
                    m.main()
            finally:
                sys.argv=old_argv
                os.chdir(cwd)
            evaluate(m,held,out/'best_model.pth',out/'fresh')

if __name__=='__main__':
    main()
