"""Extract the identical 3 x 4096 stable force record used in the locked four-arm study."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PHM = WORK / 'PHM2010_四组跨刀消融' / 'prepared'
M2 = WORK / '多机床铣削磨损_M2'
M2_REFERENCE = M2 / 'PHM扩展方案整刀复验'
CACHE = ROOT / 'input'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                               default=lambda v:v.tolist()),encoding='utf8')


def prepare():
    sys.path.insert(0,str(WORK/'多机床铣削磨损_M1'))
    import prepare_m1_slices as prep
    CACHE.mkdir(parents=True,exist_ok=True)
    for name,file,tools in [('M2',M2/'one_slice_per_run'/'per_tool_wear_stage_labels.csv',(4,5,6)),
                            ('PHM',PHM/'cuts.csv',(1,4,6))]:
        rows=pd.read_csv(file).sort_values('signal_row').reset_index(drop=True)
        np.testing.assert_array_equal(rows.signal_row, np.arange(len(rows)))
        if name=='M2':
            path=CACHE/'m2_waves.npy'
            waves=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(rows),3,4096))
            for tool in tools:
                uses=rows[rows.tool==tool]
                with np.load(M2_REFERENCE/'measurements'/f'T{tool}.npz') as f:
                    hashes=f['wave_hash']
                    np.testing.assert_array_equal(uses.signal_row,f['row'])
                for row,h in zip(uses.itertuples(index=False),hashes):
                    raw=(prep.DATA/row.file).read_bytes()
                    assert hashlib.sha256(raw).hexdigest()==row.sha256
                    x=np.stack([prep.published_vector(raw,'force_sensor_'+axis)
                                [row.start_sample:row.stop_sample_exclusive] for axis in 'xyz']).astype(np.float32)
                    assert hashlib.sha256(x.tobytes()).hexdigest()==h
                    waves[row.signal_row]=x
                print('Verified measured force',name,tool,len(uses),flush=True)
            waves.flush()
        else:
            path=PHM/'waves.npy'
            assert sha(path)==json.loads((PHM/'inputs.json').read_text(encoding='utf8'))['outputs']['waves.npy']
            waves=np.load(path,mmap_mode='r')
        assert waves.shape==(len(rows),3,4096) and np.isfinite(waves).all()
        index=rows[['signal_row','tool']].copy()
        index.to_csv(CACHE/f'{name}_index.csv',index=False)
        for held in tools:
            src=rows[rows.tool!=held][['signal_row','stage_code','tool']]
            src.to_csv(CACHE/f'{name}_source_{held}.csv',index=False)
        # Identifiers, acquisition order, wear and target labels are never model inputs.
        write(CACHE/f'{name}_manifest.json', dict(n=len(rows), shape=waves.shape,rate=25000,
              channels=['Fx','Fy','Fz'],waves_sha=sha(path),meta_sha=sha(file),force_path=str(path),
              source_counts={str(t):int((rows.tool!=t).sum()) for t in tools}))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        prepare()
