"""Rebuild the optical stage labels directly from the original ZIP and audit the primary."""
import hashlib
from io import BytesIO
from itertools import combinations
import json
from math import ceil
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from observations import DATA, HERE, PREPARED, digest


SEEDS = (42,2026,3407)


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def optical(zipfile_, tool):
    member = f'PHM10/data/train/c{tool}/c{tool}_wear.csv'
    raw=zipfile_.read(member)
    data=pd.read_csv(BytesIO(raw))
    np.testing.assert_array_equal(data.cut,np.arange(1,316))
    t=data.cut.to_numpy(dtype=float)
    t=(t-t[0])/(t[-1]-t[0])
    wear=data[['flute_1','flute_2','flute_3']].to_numpy().mean(1)
    best=np.inf
    n=len(t)
    for i,j in combinations(range(40,n-40+1,4),2):
        if j-i<40:
            continue
        x=np.column_stack((np.ones(n),t,np.maximum(t-t[i],0.),np.maximum(t-t[j],0.)))
        coef=np.linalg.lstsq(x,wear,rcond=None)[0]
        residual=wear-x@coef
        error=np.dot(residual,residual)
        if error<best:
            best=error
            knots=(i,j)
    loc=np.asarray(knots)
    thresholds=wear[loc]
    metadata={'cut_knots':data.cut.to_numpy()[loc].tolist(),'width_thresholds_um':thresholds.tolist(),
              'zip_member':member, 'sha256':hashlib.sha256(raw).hexdigest(),
              'crc32':f'{zipfile_.getinfo(member).CRC:08x}'}
    return np.searchsorted(thresholds,wear,side='right'),metadata


def check():
    index=pd.read_csv(PREPARED/'cuts.csv',usecols=['tool','run','signal_row','file','sha256'])
    benchmark=load(PREPARED/'inputs.json')
    folds={}
    records=[]
    metrics=[]
    with zipfile.ZipFile(DATA/benchmark['archive']) as source:
        for t in (1,4,6):
            y,details=optical(source,t)
            assert details['crc32']==benchmark['label_crc32'][str(t)]
            folder=HERE/'confirmation'/f'C{t}'
            scale=HERE/'duration'/f'C{t}'
            base=HERE/f'C{t}'
            seen={}
            for module in ('events','duration','ordering','confirmation'):
                path=HERE/module/f'C{t}'
                r=load(path/'receipt.json')
                chk=load(path/'blind_check.json')
                assert chk['model']==digest(path/'receipt.json') and chk['code']==digest(HERE/'verify_inputs.py')
                assert chk['all_matched_predictions_identical'] and chk['source_selection_identical']
                assert all(digest(path/k)==v for k,v in r['outputs'].items())
                lock=load(path/'lock.json')
                donor_rows=index[index.tool!=t].signal_row.to_numpy()
                assert set(lock['source_tools'])=={1,4,6}-{t} and set(lock['source_rows'])==set(donor_rows)
                seen[module]=chk['model']
            gen=load(HERE/'generation_replay'/f'C{t}.json')
            assert not gen['read_target_labels']
            assert gen['generated']==load(folder/'curves.json')['generated']
            ordered=index[index.tool==t].sort_values('run')
            assert len(ordered)==315 and ordered.file.is_unique
            with np.load(folder/'predictions.npz') as arr,np.load(scale/'predictions.npz') as duration,np.load(base/'predictions.npz') as old:
                for obj in (arr,duration,old):
                    np.testing.assert_array_equal(obj['test'],ordered.signal_row)
                stage_real=arr['confirmed_primary_real']
                for s in SEEDS:
                    q=arr[f'confirmed_primary_{s}']
                    before=duration[f'extended_geometry_select_{s}']
                    previous=old[f'baseline_{s}']
                    np.testing.assert_array_equal(np.bincount(q,minlength=3),np.bincount(before,minlength=3))
                    held=pd.DataFrame(dict(tool=t,cut=ordered.run.to_numpy(),seed=s,signal_row=ordered.signal_row.to_numpy(),
                        truth=y,prediction=q,correct=(q==y).astype(int),real_only=stage_real,before_local_order=before,
                        previous_complete=previous,source_file=ordered.file.to_numpy()))
                    records.append(held)
                    cm=confusion_matrix(y,q,labels=[0,1,2])
                    metrics.append(dict(tool=t,seed=s,correct=int(np.sum(q==y)),total=len(q),accuracy=100*np.mean(q==y),
                        macro_f1=100*f1_score(y,q,labels=[0,1,2],average='macro'),early_to_middle=int(cm[0,1]),
                        middle_to_late=int(cm[1,2]),late_to_middle=int(cm[2,1]),confusion=cm.tolist(),
                        compared_to_real_only=int(np.sum(q!=stage_real))))
                unique_file=np.array(ordered.sha256)
                for group in np.unique(unique_file):
                    mask=unique_file==group
                    if np.sum(mask)>1:
                        assert np.ptp(arr['h'][mask])==0 and all(np.ptp(arr[f'confirmed_primary_{s}'][mask])==0 for s in SEEDS)
            folds[f'C{t}']=dict(optical=details,distinct_waveforms=int(ordered.sha256.nunique()),source_locks=seen,
                                 physical_order_model=load(folder/'curves.json')['order_model'])
    result=pd.concat(records,ignore_index=True).sort_values(['tool','seed','cut']).reset_index(drop=True)
    output=HERE/'PHM2010达标方案逐切次预测.csv'
    result.to_csv(output,index=False,encoding='utf-8-sig')
    replay=pd.read_csv(output)
    assert len(replay)==2835 and len(replay.drop_duplicates(['tool','seed','cut']))==len(replay)
    # Separately compare with the general experimental scorer's independently
    # exported per-cut rows, then count correct decisions from the new CSV alone.
    batch=[]
    for frame in pd.read_csv(HERE/'逐切次评估.csv.gz',chunksize=100000,dtype={'seed':str}):
        z=frame[(frame.experiment=='confirmation')&(frame.model=='confirmed_primary')&(frame.seed!='real')].copy()
        if len(z):
            z['seed']=z.seed.astype(int)
            batch.append(z)
    cols=['tool','seed','cut','signal_row','truth','prediction']
    other=pd.concat(batch).sort_values(['tool','seed','cut']).reset_index(drop=True)
    np.testing.assert_array_equal(replay[cols].to_numpy(),other[cols].to_numpy())
    correct=(replay.truth==replay.prediction)
    np.testing.assert_array_equal(correct.astype(int),replay.correct)
    nine=replay.assign(hit=correct).groupby(['tool','seed']).hit.agg(['size','sum','mean'])
    assert len(nine)==9 and (nine['size']==315).all()
    accuracy=float(100*nine['mean'].mean())
    hit=int(nine['sum'].sum())
    np.testing.assert_allclose(accuracy,100*hit/len(replay),rtol=0.,atol=1.e-11)
    minimum=ceil(.95*len(replay))
    before=(replay.before_local_order==replay.truth)
    status=dict(primary='confirmation/confirmed_primary',code_sha256=digest(Path(__file__)),folds=folds,metrics=metrics,
        correctly_classified=hit,total=len(replay),minimum_correct=minimum,meets_95=(hit>=minimum),
        accuracy=accuracy,macro_f1=float(np.mean([row['macro_f1'] for row in metrics])),
        real_only_prediction_differences=int(np.sum(replay.real_only!=replay.prediction)),
        cross_seed_differences=int((replay.groupby(['tool','cut']).prediction.nunique()>1).sum()),
        rank_corrected=int(np.sum(correct&~before)),rank_spoiled=int(np.sum(~correct&before)),
        records_sha256=digest(output),source_file='PHM10_train.zip',original_cut_count=945)
    (HERE/'PHM2010达标方案原始标签复核.json').write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding='utf8')
    print('Per-cut audit:',hit,'/',len(replay),'minimum',minimum,'accuracy',accuracy,'macro',status['macro_f1'],
          'differences from matched real only',status['real_only_prediction_differences'],flush=True)


if __name__=='__main__':
    check()
