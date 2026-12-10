"""Offline only: goodness of fit versus changed stage assignments for real wear measurements."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PREPARED=HERE.parent/'PHM2010_四组跨刀消融/prepared'


def compare():
    frame=pd.read_csv(PREPARED/'cuts.csv',usecols=['tool','run','stage_code','wear'])
    saved=json.loads((PREPARED/'turnpoints.json').read_text(encoding='utf8'));rows=[]
    for tool,g in frame.groupby('tool'):
        g=g.sort_values('run');times=g.run.to_numpy();w=g.wear.to_numpy();y=g.stage_code.to_numpy()
        u=(times-times[0])/(times[-1]-times[0]);eligible=np.arange(40,len(g)-40+1,4)
        fits=[]
        for left,right in combinations(eligible,2):
            if right-left<40:continue
            A=np.column_stack((np.ones(len(g)),u,np.maximum(u-u[left],0),np.maximum(u-u[right],0)))
            coef=np.linalg.lstsq(A,w,rcond=None)[0];rmse=np.sqrt(np.mean((A@coef-w)**2))
            if w[right]<=w[left]:continue
            pred=np.digitize(w,[w[left],w[right]])
            fits.append(dict(lower_cut=int(times[left]),upper_cut=int(times[right]),lower_um=w[left],upper_um=w[right],
                rmse_um=rmse,changed=int(np.count_nonzero(pred!=y)),increasing=bool(np.all(np.cumsum(coef[1:])>0))))
        optimum=min(fits,key=lambda row:row['rmse_um'])
        assert [optimum['lower_cut'],optimum['upper_cut']]==saved[str(tool)]['cut_knots'] and optimum['changed']==0
        for percent in (0,5,10,20):
            allowed=[v for v in fits if v['changed']>=int(np.ceil(len(g)*percent/100)) and (percent==0 or v['increasing'])]
            if not allowed:continue
            alt=min(allowed,key=lambda row:row['rmse_um'])
            rows.append(dict(tool=int(tool),min_changed_percent=percent,best_fit_rmse_um=optimum['rmse_um'],rmse_increase_um=alt['rmse_um']-optimum['rmse_um'],**alt))
    out=pd.DataFrame(rows);out.to_csv(HERE/'阶段分界拟合敏感性.csv',index=False,encoding='utf-8-sig',float_format='%.10g')
    return out


if __name__=='__main__':print(compare().round(4).to_string(index=False))
