"""Offline inspection of real-source boundary coverage; never imported by a classifier."""
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from score import HERE,PRIOR,TOOLS
sys.path.insert(0,str(HERE.parent/'多机床铣削磨损_M1'))
from m1_wear_turnpoints import fits


def examine():
    d=pd.read_csv(PRIOR/'prepared/cuts.csv',usecols=['tool','run','wear','flute_1','flute_2','flute_3','stage_code']);knots={};target={};out=[]
    for k,g in d.groupby('tool'):
        real=g[['flute_1','flute_2','flute_3']].to_numpy();tt=g.run.to_numpy();person=[]
        for size in (1,2,3):
            for subset in combinations(range(3),size):
                m=fits(tt,real[:,subset].mean(1))[2];row=np.asarray(m['knots'],int);person.append((size,row));out.append(dict(tool=k,edges='/'.join(str(i+1) for i in subset),count=size,break_1=row[0],break_2=row[1]))
        knots[k]=person;target[k]=(tt,g.stage_code.to_numpy(),np.array(person[-1][1]))
    pd.DataFrame(out).to_csv(HERE/'实测各刃磨损分界.csv',index=False,encoding='utf-8-sig');cover=[]
    for held in TOOLS:
        t,y,c=target[held]
        for name,sizes in (('source_whole',(3,)),('source_flutes',(1,)),('source_subsets',(1,2,3))):
            s=np.stack([k for tool in TOOLS if tool!=held for size,k in knots[tool] if size in sizes]);low=s.min(0);high=s.max(0)
            # Allow all cross-combinations and all integer locations in the source
            # envelope, even when no single donor supports that pair. Give the
            # oracle perfect chronological ordering to isolate the range limitation.
            candidates=[(i,j) for i in range(low[0],high[0]+1) for j in range(low[1],high[1]+1) if j-i>=40]
            hit=np.array([np.count_nonzero(np.digitize(t,[i,j])==y) for i,j in candidates]);j=hit.argmax();opt=candidates[j]
            cover.append(dict(held=held,sources=name,lower_min=low[0],lower_max=high[0],upper_min=low[1],upper_max=high[1],actual_lower=c[0],actual_upper=c[1],oracle_lower=opt[0],oracle_upper=opt[1],oracle_correct=hit[j],oracle_accuracy=100*hit[j]/len(t)))
    frame=pd.DataFrame(cover);frame.to_csv(HERE/'源刀分界范围离线核验.csv',index=False,encoding='utf-8-sig',float_format='%.10g');return frame


if __name__=='__main__':print(examine().round(3).to_string(index=False))
