"""Repeat model selection and inference with a new row permutation and masked target metadata."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from observations import HERE,PREPARED,digest


def verify(held,family):
    if not family.isidentifier():raise ValueError(family)
    script='run_travel' if family=='integrated' else 'run_'+family
    if not (HERE/(script+'.py')).is_file():raise ValueError(family)
    run=import_module(script).run
    path=(HERE if family=='integrated' else HERE/family)/f'C{held}'
    target=pd.read_csv(PREPARED/'cuts.csv',usecols=['tool']).tool.to_numpy()==held
    original=pd.read_csv;read=[];columns={'run','wear','flute_1','flute_2','flute_3','stage_code'}
    def protected(file,*args,**kwargs):
        data=original(file,*args,**kwargs)
        if isinstance(file,(str,Path)) and Path(file).resolve()==(PREPARED/'cuts.csv').resolve():
            for k in columns.intersection(data.columns):
                # Sentinels of the original type keep strictly-source integer labels integer.
                data.loc[target,k]=-100000 if pd.api.types.is_integer_dtype(data[k]) else np.nan
            read.append(sorted(columns.intersection(data.columns)))
        return data
    with patch.object(pd,'read_csv',protected):run(held,scramble=813031,verify=True)
    assert any(set(cols)>={'run','wear','stage_code'} for cols in read)
    out=dict(code=digest(Path(__file__)),model=digest(path/'receipt.json'),masked_target_fields=read,shuffle=813031,
        source_selection_identical=True,all_matched_predictions_identical=True)
    (path/'blind_check.json').write_text(json.dumps(out,indent=2),encoding='utf8');print('Verified target-masked replay',family,held,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('held',type=int,choices=(1,4,6));p.add_argument('family');a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):verify(a.held,a.family)
