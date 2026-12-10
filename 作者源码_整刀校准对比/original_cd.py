"""Replay the local CDAGAN package on its own three speed datasets; preserve source files."""
import contextlib
import os
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from original_hi import ROOT, digest, dump

PACKAGE = ROOT.parent / '方案1/CDAGAN源代码及数据集'
SCRIPT = PACKAGE / 'code/code_CDAGAN.py'
if not SCRIPT.is_file():
    SCRIPT = ROOT / 'upstream/CDAGAN_local/code_CDAGAN.py'
    assert digest(SCRIPT)=='e60b47434732cc0110362b6947fc05bce0d5c6ae689c1c89531bf42031d83e25'
DEST = ROOT / 'original/CDAGAN'

def run():
    names=[f'{prefix}_{speed}.mat' for speed in (2000,2600,3200)
           for prefix in ('Data_512','Data_SelectIndex')]
    data=next((p for p in (PACKAGE/'data', ROOT/'upstream/CDAGAN_local/data')
               if all((p/n).is_file() for n in names)),None)
    if data is None:
        raise FileNotFoundError('Native replay needs the six original Data_512 and Data_SelectIndex MAT files for 2000, 2600, 3200 rpm. Original per-example predictions and training receipts are in original/CDAGAN.')
    if (DEST/'replay.json').is_file():
        import json
        expected=json.loads((DEST/'replay.json').read_text(encoding='utf8'))['data']
        assert all(digest(data/n)==expected[n] for n in names)
    DEST.mkdir(exist_ok=True,parents=True)
    os.environ['MPLBACKEND']='Agg'
    torch.set_num_threads(1)
    np.random.seed(999)
    cwd=Path.cwd()
    old=sys.argv
    with TemporaryDirectory(dir=DEST) as temp:
        code=Path(temp)/'code'; code.mkdir()
        native=code.parent/'Data'; native.mkdir()
        for n in names:
            try:
                os.link(data/n,native/n)
            except OSError:
                shutil.copyfile(data/n,native/n)
        try:
            os.chdir(code)
            sys.argv=[str(SCRIPT)]
            with (DEST/'training.log').open('w',encoding='utf8',buffering=1) as log, contextlib.redirect_stdout(log):
                result=runpy.run_path(str(SCRIPT),run_name='__main__')
        finally:
            os.chdir(cwd)
            sys.argv=old
    model=result['netD'].eval()
    device=result['device']
    torch.save(model.state_dict(),DEST/'final_discriminator.pt')
    values={}
    record=dict(source=digest(SCRIPT),data={n:digest(data/n) for n in names},
                epochs=result['num_epochs'],np_seed=999,train_counts=list(map(len,result['Xtr'])),
                native_last_test_real_accuracy=result['Ts_TrueAcc'][-1],native_accuracy_history=result['Ts_TrueAcc'])
    for i,sp in enumerate(result['FileRollSpeed']):
        x=result['Xts'][i]
        y=result['Yts'][i].astype(int)
        prob=[]
        with torch.inference_mode():
            for a in np.array_split(x,max(1,len(x)//16)):
                t=torch.as_tensor(a,device=device,dtype=torch.float32).unsqueeze(1)
                # The classifier processes the three branches independently at inference.
                prob.append(model([t,t,t])[2][i].cpu().numpy())
        p=np.concatenate(prob)
        values['p'+sp]=p
        values['y'+sp]=y
        record[sp]=dict(n=len(y),accuracy=accuracy_score(y,p.argmax(1)),
                        macro_f1=f1_score(y,p.argmax(1),average='macro'))
    np.savez_compressed(DEST/'all_test.npz',**values)
    dump(DEST/'replay.json',record)
    print({k:record[k] for k in result['FileRollSpeed']},flush=True)

if __name__=='__main__':
    run()
