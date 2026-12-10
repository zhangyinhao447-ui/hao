"""Apply the archived PHM central-window-only readout to M2 without acquisition-edge signals."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from prepare import ROOT, WORK, M2_REFERENCE, sha, write

sys.path.insert(0,str(M2_REFERENCE))
import primary
from m2_inputs import M2Model
from run_duration import fractions, scenarios, assign
from run_ordering import scores
import local_order
import resolution_calibration as cal
import stage_duration


class LockedModel(M2Model):
    def calibrate(self):
        opt=json.loads((self.generated/'upstream_lock.json').read_text(encoding='utf8'))
        np.testing.assert_array_equal(opt['source_rows'],self.src.signal_row)
        self.config=opt['registration']
        self.route=opt['route']
        self.setting=tuple(opt['pair_selection'])
        self.pair_gain=opt['crossing_gain']
        self.prior_type,self.wear_gain=opt['wear_choice']


def m2(held,dest):
    source=M2_REFERENCE/'expanded'/f'm2_{held}'
    model=LockedModel(held,source)
    ev=model.views['event_force']
    phase=ev.mean(1)
    durations=[]; orders=[]; landmarks=[]
    for d in sorted(model.src.tool.unique()):
        donor=model.src[model.src.tool==d]
        other=model.src[model.src.tool!=d].set_index('signal_row')
        f=model.fold(donor,other.index.to_numpy())
        valid=other.loc[f.ids]
        base=model.score(donor,f)[0]
        prior=fractions(base)
        bank=cal.proposals(ev,donor,f.ids,f.ref)
        early,late=scenarios(prior,bank,bank)
        props=stage_duration.proposals({'event':ev},donor,f,early,prior,late)
        durations.append((fractions(valid.stage_code.to_numpy())[1],early,late,props))
        names={'event_force|'+k:v for k,v in bank.items()}
        landmarks.append(cal.risk_table(base,f.ref,valid,names))
        orders.append({k:local_order.ordering_loss(v,valid.wear.to_numpy())
                       for k,v in scores(model,donor,f,phase).items()})
    event_rule=cal.learn(landmarks,('event_force',),4/315)[0]['resolution']
    duration=stage_duration.choose(durations,('geometry','guard','event'))[0]['select']
    order_key=local_order.choose(orders)[0]
    f=model.fold(model.src,np.random.default_rng(23961).permutation(model.test),outer=True)
    restore=np.argsort(f.ids)
    np.testing.assert_array_equal(f.ids[restore],model.test)
    order=scores(model,model.src,f,phase)[order_key]
    evbank={'event_force|'+k:v for k,v in cal.proposals(ev,model.src,f.ids,f.ref).items()}
    out=dict(test=model.test)
    verified=json.loads((source/'verification.json').read_text(encoding='utf8'))
    assert sha(source/'predictions.npz')==verified['predictions']
    with np.load(source/'predictions.npz') as archived:
        for seed in (42,2026,3407):
            base,_,surface=model.score(model.src,f,seed)
            early=cal.classify(f,base,surface,evbank,event_rule)
            np.testing.assert_array_equal(base[restore],archived[f'baseline_{seed}'])
            np.testing.assert_array_equal(early[restore],archived[f'event_force_resolution_{seed}'])
            first,last=fractions(early)
            props=stage_duration.proposals({'event':ev},model.src,f,np.array([first]),fractions(base),last)
            bound=sum(w*(last+strength*(props[key][0]-last)) for (key,strength),w in duration)
            p=assign(f,early,bound)
            if order_key!='incumbent':
                p=local_order.allocate(p,order,f.ref['ht'],model.mu[f.ids])
            out[f'pred_{seed}']=p[restore]
    np.savez_compressed(dest/f'M2_{held}.npz',**out)
    write(dest/f'M2_{held}.json',dict(source_lock=sha(source/'upstream_lock.json'),early=event_rule,
          duration=duration,ordering=order_key,target_time_index_used=False,cutting_edges_used=False))


def run():
    dest=ROOT/'central_control'
    dest.mkdir(exist_ok=True)
    for h in (1,4,6):
        old=WORK/'PHM2010_当前方案四组复验'/'ordering'/f'C{h}'
        rec=json.loads((old/'receipt.json').read_text(encoding='utf8'))
        assert sha(old/'predictions.npz')==rec['outputs']['predictions.npz']
        with np.load(old/'predictions.npz') as f:
            np.savez_compressed(dest/f'PHM_{h}.npz',test=f['test'],
                                **{f'pred_{s}':f[f'ordered_central_{s}'] for s in (42,2026,3407)})
    for h in (4,5,6):
        m2(h,dest)
        print('Central-only complete',h,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run()
