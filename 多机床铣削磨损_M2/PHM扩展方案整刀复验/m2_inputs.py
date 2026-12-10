"""Refit the archived PHM source choices on the two available M2 donors in each fold."""
import json
from pathlib import Path

import numpy as np
import safe_transfer
from incumbent import Incumbent, classifier, crossing, ce, exp, ib, inc, paired_coordinates, prior, sensor_summary
from primary import ROOT, digest, write_json
from strict_source import split, PACK


def robust_choice(accuracies, protect):
    cv = np.asarray(accuracies)
    utility = .5*(cv.min(0)+cv.mean(0))
    allowed = np.flatnonzero((cv-cv[:,[0]]).min(0) >= -1.) if protect else np.arange(1,len(utility))
    return int(allowed[np.argmax(utility[allowed])])


class M2Model(Incumbent):
    def __init__(self, held, dest):
        self.held, self.generated = held, dest
        self.src, self.test = split(held)
        self.source_dir = ROOT / 'strict_source' / f'T{held}'
        selection = json.loads((self.source_dir/'selection.json').read_text(encoding='utf8'))
        self.cfg = selection['cfg']
        self.keys = tuple(map(tuple,selection['keys']))
        self.rank = tuple(selection['rank'])
        self.mu = np.load(PACK/'force_means.npy')
        self.legacy = np.load(exp.old.FLUCTUATION,mmap_mode='r')
        stacks = {}
        for tool in (4,5,6):
            file = ROOT/'measurements'/f'T{tool}.npz'
            sign = json.loads(file.with_suffix('.json').read_text(encoding='utf8'))
            assert sign['sha256']==digest(file) and sign['script']==digest(ROOT/'measure.py')
            with np.load(file) as arrays:
                for k in arrays.files:
                    stacks.setdefault(k,[]).append(arrays[k])
        np.testing.assert_array_equal(np.concatenate(stacks.pop('row')), np.arange(len(self.mu)))
        self.orders=np.concatenate(stacks.pop('orders'))
        halves=np.concatenate(stacks.pop('halves'))
        self.average=halves.mean(1)
        self.difference=halves[:,0]-halves[:,1]
        del halves
        self.groups=np.concatenate(stacks.pop('wave_hash'))
        self.views={name:np.concatenate(stacks.pop(key)) for name,key in
                    [('entry_force','entry'),('response_force','response'),('event_force','event')]}
        self.summary=sensor_summary(self.mu,self.orders)
        self.calibration_dir=ROOT/'calibration'
        # The archived backup opens its source-validation errors from this location.
        ce.OLD=self.calibration_dir
        self.calibrate()

    def canonical(self, ids, aux):
        return ids[exp.old.anonymous_order(self.mu[ids],aux[ids])]

    def route_for_target(self):
        tr, te = self.src.signal_row.to_numpy(), self.test
        tensor={'legacy':self.legacy,'orders':self.orders}[self.config['view']]
        floor,widths,smallest=safe_transfer.compression_floor(self.src)
        details=dict(floor=floor,donor_widths=widths,donor_jackknife_min=smallest)
        if self.config['mode']=='anchor':
            return 'anchored',details
        ids=self.canonical(te,self.orders[:,:,-1,-1])
        args=(self.mu,tensor,self.orders,tr)
        tail=(self.src,self.keys,self.rank,self.cfg,self.config)
        bounds=classifier.primary(*args,ids,*tail)[3]
        details['registered_bounds']=bounds
        if (np.diff(np.r_[0.,bounds,1.])>=floor).all():
            return 'registered',details
        errors=classifier.co.learn_reliability(self.mu[tr],tensor[tr],self.summary[tr],self.src,
                                               self.keys,self.rank,self.cfg,self.config['normalize'])
        path=self.calibration_dir/'consensus'/'force'/f'C{self.held}'/'source_lock.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        write_json(path,dict(signed_cv_errors=errors,source_tools=sorted(map(int,self.src.tool.unique()))))
        ids=self.canonical(te,self.summary)
        bounds=classifier.backup(*args,ids,*tail,errors)[3]
        details['backup_bounds']=bounds
        return ('boundary_calibrated' if (np.diff(np.r_[0.,bounds,1.])>=floor).all() else 'anchored'),details

    def calibrate(self):
        src=self.src
        tr=src.signal_row.to_numpy()
        self.config,grid=classifier.first.select(self.mu[tr],{'legacy':self.legacy[tr],'orders':self.orders[tr]},
                self.orders[tr],src,self.keys,self.rank,self.cfg,'force')
        grid.to_csv(self.generated/'registration_grid.csv',index=False)
        self.route,route_details=self.route_for_target()
        print('Source registration',self.held,self.config,self.route,flush=True)
        pairs=[(0.,0.)]+[(s,a) for a in (.25,.65,1.) for s in (.45,1.4)]
        cv=[]
        folds=[]
        for d in sorted(src.tool.unique()):
            donor=src[src.tool==d]
            valid=src[src.tool!=d].set_index('signal_row')
            ids=self.canonical(valid.index.to_numpy(),self.orders[:,:,-1,-1])
            truth=valid.loc[ids,'stage_code'].to_numpy()
            ys,domains=donor.stage_code.to_numpy(),donor.tool.to_numpy()
            errors=[]
            for setting in pairs:
                x,t,_,bias=paired_coordinates(self.mu,self.legacy,self.orders,self.average,self.difference,
                    donor,ids,self.keys,self.rank,self.cfg,self.config,setting,self.held,None)
                pred=classifier.original(x,t,ys,domains,self.keys,self.cfg,bias)[1]
                errors.append(100*np.mean(pred==truth))
            cv.append(errors)
            folds.append((donor,ids,truth))
        self.setting=pairs[robust_choice(cv,False)]
        self.pair_gain=0.
        self.prior_type,self.wear_gain='incumbent',0.
        strengths=(0.,.15,.4,1.,2.5)
        crossing_cv=[]
        measured=[]
        for donor,ids,truth in folds:
            f=self.fold(donor,ids)
            y=donor.stage_code.to_numpy()
            m,p=classifier.original(f.x,f.target,y,donor.tool.to_numpy(),self.keys,self.cfg,f.bias)
            crossing_cv.append([100*np.mean((p if s==0 else crossing.choose(f.ref,m,p,f.crossing,s)[0])==truth)
                                for s in strengths])
            measured.append((donor,truth,f,m,p))
        self.pair_gain=strengths[robust_choice(crossing_cv,True)]
        options=[('incumbent',0.)]+[(k,s) for s in (.3,1.,3.) for k in
                                     ('consensus','aligned/both','unregistered/both','harmonics/both')]
        wear_cv=[]
        for donor,truth,f,m,p in measured:
            idx=donor.signal_row.to_numpy()
            a,b=ib.observations(self.mu,self.average,self.difference,donor,f.ids,self.rank,self.setting[0])
            measured_families={'aligned/both':(f.x,f.target),'unregistered/both':(a,b),
                               'harmonics/both':(self.summary[idx],self.summary[f.ids])}
            evidence={key:inc.surfaces(i,j,f.ref,donor.wear.to_numpy())[1]['both']
                      for key,(i,j) in measured_families.items()}
            evidence['consensus']=np.median(np.stack(list(evidence.values())),axis=0)
            h=f.ref['ht']
            score=ib.scores(h,m,p,f.crossing,self.pair_gain)
            base=crossing.choose(f.ref,m,p,f.crossing,self.pair_gain)[0] if self.pair_gain else p
            wear_cv.append([100*np.mean((base if k=='incumbent' else inc.select(h,score,f.knots,evidence[k],s)[0])==truth)
                            for k,s in options])
        self.prior_type,self.wear_gain=options[robust_choice(wear_cv,True)]
        write_json(self.generated/'upstream_lock.json',dict(source_rows=tr,donors=sorted(map(int,src.tool.unique())),
            registration=self.config,route=self.route,route_details=route_details,pair_options=pairs,
            paired_cv=cv,pair_selection=self.setting,crossing_options=strengths,crossing_cv=crossing_cv,
            crossing_gain=self.pair_gain,wear_options=options,wear_cv=wear_cv,wear_choice=[self.prior_type,self.wear_gain]))
        print('Source paired and increment rules',self.held,self.setting,self.pair_gain,self.prior_type,self.wear_gain,flush=True)

    def generate(self, fold):
        spectra={}
        for tool in self.src.tool.unique():
            with np.load(self.source_dir/f'spectrum_T{tool}.npz') as z:
                spectra[tool]={k:z[k] for k in z.files}
        banks=prior.banks_for(self.src,fold.x,self.held,spectra)
        with np.load(self.source_dir/'plan.npz') as plan:
            for key in ('left','right','donor','time','wear','cond','wear_fraction','time_fraction'):
                np.testing.assert_array_equal(np.concatenate([v[key] for v in banks[1]]),plan[key])
        y=self.src.stage_code.to_numpy()
        for seed in incumbent_seeds():
            anchor,core,spectrum,step,log=prior.head.train_source_generation(fold.x,y,self.keys,*banks,seed)
            np.savez_compressed(self.generated/f'features_{seed}.npz',anchor=anchor,core=core,spectrum=spectrum,step=step)
            write_json(self.generated/f'train_{seed}.json',log)
            print('Expanded generator',self.held,seed,len(core),flush=True)


def incumbent_seeds():
    return prior.four.SEEDS
