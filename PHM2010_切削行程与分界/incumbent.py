"""Replay the archived, source-selected paired GAN/Tucker classifier in a new fold."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent/'PHM2010_分刃曲线迁移'
sys.path.insert(0,str(ARCHIVE))
import calibrate_decisions as classifier
import independent_boundaries as ib
import transition_pairs as crossing
import wear_increments as inc
from ordinal import score_knots, sensor_summary
from run_curve import SEEDS, arrays, ce, exp, prior, split
from run_transition import paired_coordinates


@dataclass
class Fold:
    ids: np.ndarray
    ref: dict
    knots: np.ndarray
    x: np.ndarray
    target: np.ndarray
    bias: np.ndarray
    crossing: np.ndarray
    wear_score: np.ndarray


class Incumbent:
    def __init__(self, held):
        self.held=held
        self.generated,self.transition,self.previous=[ARCHIVE/k/f'C{held}' for k in ('paired','transition','increments')]
        for folder in (self.generated,self.transition,self.previous):
            assert all(prior.sha(folder/name)==v for name,v in classifier.load(folder/'receipt.json')['outputs'].items())
        _,self.test,self.src,_,_,self.keys,self.rank,self.cfg=split(held)
        self.mu,self.legacy,_=arrays()
        self.orders=np.load(ce.OLD/'features/orders.npy',mmap_mode='r')[:,:3]
        self.summary=sensor_summary(self.mu,self.orders)
        halves=np.load(ARCHIVE/'features/paired_tensor.npy',mmap_mode='r')
        self.average=halves.mean(1);self.difference=halves[:,0]-halves[:,1]
        self.setting=classifier.load(self.generated/'lock.json')['selected']
        self.pair_gain=classifier.load(self.transition/'lock.json')['chosen']
        self.prior_type,self.wear_gain=classifier.load(self.previous/'lock.json')['selected']
        self.config=classifier.load(ce.OLD/f'revised/force/C{held}/lock.json')['choice']
        self.route=classifier.load(ce.OLD/f'safe/force/C{held}/lock.json')['selected']

    def fold(self,table,rows,outer=False):
        route=self.route if outer else None
        aux=self.summary if route=='boundary_calibrated' else self.orders[:,:,-1,-1]
        ids=rows[exp.old.anonymous_order(self.mu[rows],aux[rows])]
        x,t,ref,bias=paired_coordinates(self.mu,self.legacy,self.orders,self.average,self.difference,table,ids,
            self.keys,self.rank,self.cfg,self.config,self.setting,self.held,route)
        a,b=ib.observations(self.mu,self.average,self.difference,table,ids,self.rank,self.setting[0]);idx=table.signal_row.to_numpy()
        families={'aligned':(x,t),'unregistered':(a,b),'harmonics':(self.summary[idx],self.summary[ids])}
        grid=inc.geometry(len(ids))[0];w=table.wear.to_numpy();wear_score=np.zeros(len(grid))
        if self.prior_type=='consensus':
            wear_score=np.median([inc.surfaces(i,j,ref,w)[1]['both'] for i,j in families.values()],axis=0)
        elif self.prior_type!='incumbent':
            family,model=self.prior_type.split('/');i,j=families[family];wear_score=inc.surfaces(i,j,ref,w)[1][model]
        return Fold(ids,ref,grid,x,t,bias,crossing.evidence(x,t,ref,table.stage_code.to_numpy()),wear_score)

    def score(self,table,fold,seed='real'):
        fake=None
        if seed!='real':
            with np.load(self.generated/f'features_{seed}.npz') as f:fake=(f['anchor'],f['core'])
        m,p=classifier.original(fold.x,fold.target,table.stage_code.to_numpy(),table.tool.to_numpy(),self.keys,self.cfg,fold.bias,fake)
        h=fold.ref['ht'];score=ib.scores(h,m,p,fold.crossing,self.pair_gain);left,right=fold.knots.T
        surface=score[left,0]+score[right,1]+self.wear_gain*fold.wear_score
        if self.wear_gain:
            original,thresholds=decode(h,fold.knots,surface)
        elif self.pair_gain:
            original,thresholds=crossing.choose(fold.ref,m,p,fold.crossing,self.pair_gain)
        else:
            original=p;thresholds=score_knots(h,np.eye(3)[p])
        return original,thresholds,surface


def decode(h,grid,surface):
    order=np.sort(h);selected=grid[np.argmax(surface)];bounds=(order[selected-1]+order[selected])/2
    return np.digitize(h,bounds),bounds
