"""Offline ablation of decision fusion: evaluate each frozen trajectory's own knot estimates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import isotonic_regression

from incumbent import HERE, ce
from observations import PREPARED,digest


def inspect():
    answer=[];grid=np.rint(ce.geometry(315)[-1]*315).astype(int)
    rows=pd.read_csv(PREPARED/'cuts.csv',usecols=['signal_row','stage_code']).set_index('signal_row')
    for t in (1,4,6):
        for group,folder in [('integrated',HERE),('differences',HERE/'differences')]:
            p=folder/f'C{t}';receipt=json.loads((p/'receipt.json').read_text(encoding='utf8'));assert digest(p/'curves.json')==receipt['outputs']['curves.json'];trace=json.loads((p/'curves.json').read_text(encoding='utf8'))['calibration']
            with np.load(p/'predictions.npz') as pred:h=pred['h'];y=rows.loc[pred['test'],'stage_code'].to_numpy()
            u=np.sort(h)
            def append(family,key,method,index):
                threshold=(u[index-1]+u[index])/2.;det=np.digitize(h,threshold)
                answer.append(dict(tool=t,group=group,observation=family,model=key,criterion=method,
                    first=int(index[0]),second=int(index[1]),correct=int(np.sum(det==y)),n=len(y)))
            for family,curves in trace.items():
                for key,d in curves.items():
                    if group=='integrated':
                        w=np.array(d['relative_wear']);q=np.array(d['source_optical_fractions']);error=np.sum((w[grid]-q)**2,axis=1);append(family,key,'wear_fraction',grid[np.argmin(error)])
                    else:w=isotonic_regression(np.array(d),increasing=True)
                    bends=ce.projection(w[:,None]).ravel();append(family,key,'curve_fit',grid[np.argmax(bends)])
    a=pd.DataFrame(answer);a.to_csv(HERE/'独立曲线分界离线检查.csv',index=False,encoding='utf-8-sig');return a


if __name__=='__main__':
    d=inspect();print('Best retrospective raw curve by cutter',d.groupby('tool').correct.max().to_dict());print(d[d.tool==4].nlargest(4,'correct').to_string(index=False))
