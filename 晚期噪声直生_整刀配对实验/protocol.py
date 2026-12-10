"""Use the same sealed cutter coordinates, source plans, SVMs and complete-cutter rules in both arms."""
import hashlib
import json
import os
import pickle
import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import torch
from scipy.optimize import nnls
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
AUDIT = WORK/'作者源码_整刀校准对比'
sys.path.insert(0,str(AUDIT))
import cached_calibration as cached
from original_hi import digest, dump

native = cached.native
read = cached.read
M2 = WORK/'多机床铣削磨损_M2'
EXP = cached.REF
PHM = cached.PHM
CURVE = cached.CURVE
PHM_DATA = WORK/'PHM2010_四组跨刀消融'
LATE = M2/'阶段约束张量迁移_八轮实验'
SPEC = M2/'晚期配对残差与窄带谱'
BOUND = M2/'晚期生成_分类边界修正'
SEEDS = (42,2026,3407)
SETS = {'M2':(4,5,6),'PHM':(1,4,6)}
PAIRS = ((0,1),(0,2),(1,2))


def atom_npz(path, **values):
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**values)
    os.replace(temp,path)


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs,40), nn.LeakyReLU(.2), nn.Linear(40,40),
                         nn.LeakyReLU(.2), nn.Linear(40,outputs))


def no_process(q):
    np.testing.assert_array_equal(q,np.broadcast_to([0.,1.],q.shape))
    return np.zeros_like(q)


GAN = native(M2/'全量源刀早晚期生成/wear_gan.py','critic_loss',torch=torch,GP=10.)
GAN.NOISE, GAN.network, GAN.process_coordinates = 8, network, no_process
LATE_MODULE = native(LATE/'late_generation.py','polynomial wear_estimator LateBank PairGenerator moment_term generate',
                     torch=torch, nn=nn, Ridge=Ridge, StandardScaler=StandardScaler, spearmanr=spearmanr,
                     nnls=nnls, cdist=cdist, BATCH=32, STEPS=180, MIN_SPAN=5., RUN_GAP=40, Q_MAX=1.5, gan=GAN)
LATE_MODULE.gan, LATE_MODULE.BATCH, LATE_MODULE.STEPS = GAN, 32, 180
LATE_MODULE.MIN_SPAN, LATE_MODULE.Q_MAX = 5., 1.5
fold_banks = native(LATE/'run_augmentation.py','fold_banks',gen=LATE_MODULE).fold_banks


def distances(query, train, train_norm):
    dist = np.einsum('ij,ij->i',query,query)[:,None]+train_norm[None,:]-2.*(query@train.T)
    return np.maximum(dist,0.,out=dist)


margins = native(BOUND/'boundary.py','MarginSVM wear_projection protect late_y fuse_margins',
                 SVC=SVC,PAIRS=PAIRS,local=NS(old=NS(base=NS(distances=distances))))
votes = native(M2/'完整方案诊断与修正_v1/pair_readout.py','votes').votes
local = native(M2/'T5早中期误判_仅晚期校正/local_reference.py','fractions reference_side combine',
               cdist=cdist,K=15)
four = native(M2/'四组递进消融/run_comparison.py','decision_pair measured_side augmented_scores',
              local=local,boundary=margins)


def sensor_score(x, v, labels, keys):
    scores=[]
    for idx,key in zip([slice(None,3),slice(3,None)],keys):
        model=margins.MarginSVM(x[:,idx],labels,key)
        scores.append(votes(model.raw(v[:,idx])/model.scale))
    return scores


exp = NS(readout=sensor_score, fuse=lambda z,w:(1-w)*z[0]+w*z[1])
four.local,four.votes=local,votes
classifier = native(CURVE/'calibrate_decisions.py','original',exp=exp,four=four)
dec = native(PHM/'incumbent.py','decode').decode
ibo = native(CURVE/'independent_boundaries.py','normalize scores')
cross = native(CURVE/'transition_pairs.py','choose')
knots = native(WORK/'PHM2010_迁移诊断与修正/ordinal.py','score_knots').score_knots
curve = native(CURVE/'curve_evidence.py','geometry projection',lru_cache=lru_cache,combinations=combinations)
hist = native(PHM/'history_calibration.py','schedules sample labels',lru_cache=lru_cache,ce=curve)
cal = native(PHM/'resolution_calibration.py','classify',decode=dec)
dur = native(PHM/'stage_duration.py','proposals',hist=hist)
timing = native(PHM/'run_duration.py','assign fractions')
confirm = native(PHM/'run_confirmation.py','group_scores fixed_counts')


def rule(records):
    keys=[('base',0.)]
    for axis in records:
        for item in axis:
            k=item['readout'],item['mix']
            if k not in keys:
                keys.append(k)
    weight=np.zeros((len(keys),2))
    for j,axis in enumerate(records):
        for item in axis:
            weight[keys.index((item['readout'],item['mix'])),j]=item['weight']
    np.testing.assert_allclose(weight.sum(0),1.)
    return keys,weight


class Fold:
    def __init__(self, dataset, held):
        self.ds,self.held=dataset,held
        self.dest=HERE/'正式结果'/dataset/str(held)
        self.dest.mkdir(parents=True,exist_ok=True)
        self.ref=EXP/('expanded' if dataset=='M2' else 'reference')/f'{dataset.lower()}_{held}'
        self.generated=self.ref if dataset=='M2' else CURVE/'paired'/f'C{held}'
        cache=AUDIT/'geometry'/dataset/str(held)/'source_geometry.pkl'
        meta=read(cache.with_suffix('.json'))
        assert digest(cache)==meta['sha256'] and digest(self.ref/'predictions.npz')==meta['reference_sha']
        with cache.open('rb') as stream:
            geometry=cached.FoldReader(stream).load()
        if dataset=='M2':
            self.model,self.views,self.groups=cached.m2_inputs(held,self.ref)
            srcdir=EXP/'strict_source'/f'T{held}'
        else:
            self.model,self.views,self.groups=cached.phm_inputs(held)
            srcdir=PHM_DATA/'results'/f'C{held}'
        self.table=self.model.src
        self.donors=tuple(sorted(map(int,self.table.tool.unique())))
        assert set(self.donors)==set(SETS[dataset])-{held}
        self.f,self.observations,self.orders=geometry[self.donors]
        self.ids=self.model.test
        self.restore=np.argsort(self.f.ids)
        np.testing.assert_array_equal(self.f.ids[self.restore],self.ids)
        self.keys=self.model.keys
        self.y=self.table.stage_code.to_numpy()
        self.dom=self.table.tool.to_numpy()
        self.x,self.v=self.f.x,self.f.target
        self.planfile=srcdir/'plan.npz'
        with np.load(self.planfile) as p:
            self.plan={k:p[k] for k in p.files}
        np.testing.assert_array_equal(self.plan['tr'],self.table.signal_row)
        np.testing.assert_array_equal(self.plan.get('test',self.plan.get('te')),self.ids)
        self.audit_sha=dict(geometry=meta['sha256'],plan=digest(self.planfile),primary=digest(self.ref/'primary_lock.json'))
        current=read(self.ref/'primary_lock.json')
        self.rules=(rule(current['early']),rule(current['late']),current['duration'],current['local_order'])
        self.reader=native(EXP/'primary.py','readout',incumbent=NS(SEEDS=()),stage_duration=dur,cal=cal,
             observe=lambda views,table,fold:self.observations,
             scores=lambda m,table,fold,phase:self.orders,**vars(timing),**vars(confirm)).readout

    def samples(self):
        table=self.table.copy()
        table['cumulated_tool_contact_time']=60.*table.run
        tr=np.arange(len(table))
        banks,draws=fold_banks(dict(tr=tr,source_y=self.y,source_x=self.x),table,
                     np.broadcast_to([0.,1.],(len(table),2)),self.held)
        for k in ('left','right','donor','wear','time_fraction','wear_fraction','cond'):
            np.testing.assert_array_equal(np.concatenate([v[k] for v in draws]),self.plan[k])
        for b,d in zip(banks,draws):
            assert b.tool in self.donors
            assert np.isin(np.r_[d['left'],d['right']],b.row).all()
            assert (self.table.set_index('signal_row').loc[b.row,'stage_code']==2).all()
        return banks,draws

    def sourcespec(self, bank):
        if self.ds=='M2':
            file=EXP/'strict_source'/f'T{self.held}'/f'spectrum_T{bank.tool}.npz'
            with np.load(file) as z:
                np.testing.assert_array_equal(z['rows'],bank.row)
                return z['side']
        feat=native(SPEC/'spectral.py','line_strength describe',N=4096,K=8,SIDE_DIM=59,HANN=np.hanning(4096),
                    SEARCH_RADIUS=3,T=np.arange(4096)/4096,EDGES=np.array([1,16,32,64,128,256,512,1024,1536,2049]))
        records=read(PHM_DATA/'results'/f'C{self.held}'/'fold.json')['donors']
        centers=np.array(next(d['spectrum_bins'] for d in records if d['tool']==bank.tool))
        waves=np.load(PHM_DATA/'prepared/waves.npy',mmap_mode='r')
        return np.stack([feat.describe(waves[i].astype(float),centers)[0] for i in bank.row])

    def predict(self, base, core):
        z,p=classifier.original(self.x,self.v,self.y,self.dom,self.keys,self.model.cfg,
                                self.f.bias,extra=(base,core))
        compute=native(PHM/'incumbent.py','Incumbent.score',ib=ibo,crossing=cross,decode=dec,
                       score_knots=knots,classifier=NS(original=lambda *args:(z,p))).score
        self.model.score=lambda table,f,seed:compute(self.model,table,f,'real')
        output=self.reader(self.model,self.views,self.groups,self.rules,self.f)
        return dict(ids=self.ids,direct=p[self.restore],scores=z[self.restore],
                    **{k[:-5]:v for k,v in output.items() if k.endswith('_real')})

    def check_original(self,seed,data):
        file=AUDIT/'calibrated'/self.ds/str(self.held)/'ours.npz'
        assert digest(file)==read(file.with_suffix('.json'))['predicted']
        with np.load(file) as old:
            np.testing.assert_array_equal(data['ids'],old['test'])
            for k in ('direct','baseline','event_force_resolution','entry_plus_force_resolution',
                      'extended_geometry_select','confirmed_primary'):
                np.testing.assert_array_equal(data[k],old[f'{k}_{seed}'],err_msg=f'{self.ds}/{self.held}/{seed}/{k}')


def check(dataset,held):
    fold=Fold(dataset,held)
    banks,draws=fold.samples()
    for b,d in zip(banks,draws):
        print(dataset,held,b.tool,len(b.x),len(d['left']),fold.sourcespec(b).shape,flush=True)
    for seed in SEEDS:
        with np.load(fold.generated/f'features_{seed}.npz') as z:
            data=fold.predict(z['anchor'],z['core'])
        fold.check_original(seed,data)
    print('Original predictions and all five calibration stages verified',dataset,held,flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        check(sys.argv[1],int(sys.argv[2]))
