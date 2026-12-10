"""Post-fit diagnostics. The results of this script are never consumed by a training entry point."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from incumbent import ce,decode
from observations import HERE,PREPARED,digest


def audit():
    labels=pd.read_csv(PREPARED/'cuts.csv').set_index('signal_row')
    all_rows=[]
    curves=[]
    for held in (1,4,6):
        folder=HERE/'resolution'/f'C{held}'
        receipt=json.loads((folder/'receipt.json').read_text(encoding='utf8'))
        trace=folder/'curves.json'
        assert receipt['outputs']['curves.json']==digest(trace)
        with np.load(folder/'predictions.npz') as m:
            h=m['h'];group=labels.loc[m['test']];n=len(h)
        estimate=json.loads(trace.read_text(encoding='utf8'))['full_history_estimates']
        grid=np.rint(ce.geometry(n)[-1]*n).astype(int)
        truth=group.stage_code.to_numpy()
        for model,fract in estimate.items():
            distance=np.sum((grid-np.asarray(fract)*n)**2,axis=1)
            pred,_=decode(h,grid,-distance)
            k=grid[np.argmin(distance)]
            all_rows.append(dict(sensor_readout=model,tool=held,first=int(k[0]),second=int(k[1]),
                                 correct=int(np.sum(pred==truth)),n=n))
        ordered=group.sort_values('run')
        u=np.linspace(0.,1.,n)
        y=ordered.stage_code.to_numpy()
        knots=[np.flatnonzero(y>=j)[0] for j in (1,2)]
        design=np.column_stack((u**0,u,np.maximum(u[:,None]-u[knots],0.)))
        params=np.linalg.lstsq(design,ordered.wear.to_numpy(),rcond=None)[0]
        slopes=np.cumsum(params[1:])/(n-1)
        curves.append(dict(tool=held,first=int(ordered.run.iloc[knots[0]]),second=int(ordered.run.iloc[knots[1]]),
                           early_um_per_cut=slopes[0],middle_um_per_cut=slopes[1],late_um_per_cut=slopes[2],
                           late_acceleration_to_early_deceleration=float(-params[3]/params[2])))
    frame=pd.DataFrame(all_rows)
    frame.to_csv(HERE/'候选分界离线评分.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(curves).to_csv(HERE/'光学分段斜率离线核验.csv',index=False,encoding='utf-8-sig')
    top=frame[frame.tool==4].sort_values('correct',ascending=False).iloc[0]
    print('Offline-only per-tool outcome of the readout closest to C4',frame[frame.sensor_readout==top.sensor_readout].to_string(index=False))
    sums=frame.groupby('sensor_readout').correct.sum()
    print('Retrospective best common readout:',int(sums.max()),'/ 945')


if __name__=='__main__':
    audit()
