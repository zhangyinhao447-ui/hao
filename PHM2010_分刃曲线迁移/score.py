"""Open target labels only after every source-selection lock and prediction set verifies."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
TOOLS=(1,4,6);SEEDS=(42,2026,3407)
OLD=HERE.parent/'PHM2010_迁移诊断与修正'
PRIOR=HERE.parent/'PHM2010_四组跨刀消融'


def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf8')


def metrics(y,p):
    cm=np.bincount(3*y+p,minlength=9).reshape(3,3);tp=cm.diagonal()
    r=100*tp/cm.sum(1);f=200*tp/np.maximum(cm.sum(0)+cm.sum(1),1)
    return dict(correct=int(tp.sum()),n=int(len(y)),acc=100*tp.sum()/len(y),macro=float(f.mean()),early=r[0],middle=r[1],late=r[2]),cm


def score():
    # Deliberately collect and check every prediction hash before accessing the truth table.
    arms={};sealed={};info={};checks=[]
    for t in TOOLS:
        old=OLD/f'safe/force/C{t}';r=load(old/'receipt.json');assert sha(old/'pred.npz')==r['sha256']
        sealed[f'{t}/previous']=dict(lock=sha(old/'lock.json'),pred=r['sha256'])
        with np.load(old/'pred.npz') as z:arms[t,'previous']={k:z[k] for k in z.files}
        for method in ('structured','calibrated','absolute','emissions','pulse','history','ordinal_guard','metric','local','prevalence','force_control','privileged','contact','dynamics','paired','transition','independent','increments','blade_rates','phase_validation','profiles_v2','extrapolation','sensor_inverse','relative_wear','conditional_force','conditional_multisensor'):
            root=HERE/method/f'C{t}';rec=load(root/'receipt.json');lock=load(root/'lock.json')
            assert all(sha(root/p)==v for p,v in rec['outputs'].items())
            assert sorted(lock['sources'])==sorted(set(TOOLS)-{t})
            sealed[f'{t}/{method}']=dict(lock=sha(root/'lock.json'),pred=sha(root/'pred.npz'))
            with np.load(root/'pred.npz') as z:arms[t,method]={k:z[k] for k in z.files}
            if method in ('force_control','privileged'):
                assert lock['target_extra_channels']==0
                assert lock['source_extra_channels']==(4 if method=='privileged' else 0)
                test_rows=arms[t,method]['test']
                source_rows=np.setdiff1d(np.arange(945),test_rows)
                observed=np.asarray(lock['extra_signal_rows'],dtype=int)
                np.testing.assert_array_equal(observed,source_rows if method=='privileged' else np.empty(0,dtype=int))
            if method in ('conditional_force','conditional_multisensor'):
                assert lock['extra_target_channels']==(4 if method=='conditional_multisensor' else 0)
            with np.load(PRIOR/f'results/C{t}/plan.npz') as plan:
                for s in SEEDS:
                    fp=root/f'features_{s}.npz'
                    if method in ('metric','dynamics'):
                        fp=HERE/f'ordinal_guard/C{t}/features_{s}.npz';assert sha(fp)==load(root/'trace.json')['generated_inputs'][str(s)]
                    if method in ('transition','independent','increments','blade_rates','phase_validation','profiles_v2','extrapolation','sensor_inverse','relative_wear','conditional_force','conditional_multisensor'):
                        fp=HERE/f'paired/C{t}/features_{s}.npz';assert sha(fp)==load(root/'trace.json')['generated_inputs'][str(s)]
                    with np.load(fp) as f:
                        assert len(f['core'])==len(f['anchor'])==len(plan['donor'])
                        assert np.isfinite(f['core']).all() and np.isfinite(f['anchor']).all()
                        checks.append(dict(tool=t,method=method,seed=s,generated=len(f['core'])))
            if method=='calibrated':info[t]=lock
            if method=='absolute':info[t]['guarded']=lock['selected']
        arms[t,'source_selected']=arms[t,info[t]['formal']]
        arms[t,'guarded_absolute']=arms[t,info[t]['guarded']]
        guard_path=HERE/f'paired_selection/C{t}.json';guard=load(guard_path)
        assert set(guard['sources'])==set(TOOLS)-{t} and all(sha(HERE/k)==v for k,v in guard['selection_inputs_only'].items())
        assert guard['code']==sha(HERE/'guard_paired.py')
        arms[t,'guarded_paired']=arms[t,guard['selected']];info[t]['paired']=guard['selected']
        sealed[f'{t}/guarded_paired']=dict(lock=sha(guard_path),pred=sealed[f"{t}/{guard['selected']}"]['pred'])
    dump(HERE/'scoring_inputs.json',dict(sealed=sealed,selection={t:{'first':v['formal'],'absolute':v['guarded'],'paired':v['paired']} for t,v in info.items()}))
    truth=pd.read_csv(PRIOR/'prepared/cuts.csv',usecols=['tool','run','stage_code','signal_row'])
    percut=[];cms=[];stats=[];bounds=[]
    for (tool,method),a in arms.items():
        ii=a['test'];ref=truth.set_index('signal_row').loc[ii]
        assert ii.shape==(315,) and np.unique(ii).size==315 and (ref.tool==tool).all()
        yy=ref.stage_code.to_numpy();variants={'full':'full'}
        if 'landmark' in a:
            variants['svm']='svm';lo,hi=a['bounds'];h=a['h'];ss=np.argsort(h)
            # Retrospective separability only: maximum correct decisions when truth is available to set both breaks.
            pr=np.pad(np.eye(3,dtype=int)[yy[ss]].cumsum(0),((1,0),(0,0)))
            li,ui=np.triu_indices(len(yy)+1,k=1)
            gain=pr[li,0]+pr[ui,1]-pr[li,1]+pr[-1,2]-pr[ui,2];j=gain.argmax()
            bounds.append(dict(tool=tool,method=method,estimate_early_middle=lo,estimate_middle_late=hi,
                 oracle_lower=li[j]/len(yy),oracle_upper=ui[j]/len(yy),oracle_order_accuracy=100*gain[j]/len(yy),landmark_accuracy=100*np.mean(a['landmark']==yy)))
        if 'proposal_real' in a:variants['before_gate']='proposal'
        for variant,key in variants.items():
            for seed in ('real',*SEEDS):
                pp=a[f'{key}_{seed}'];assert pp.shape==yy.shape and set(np.unique(pp))<=set(range(3))
                m,cm=metrics(yy,pp);stats.append(dict(tool=tool,method=method,variant=variant,seed=str(seed),**m))
                cms.append(dict(tool=tool,method=method,variant=variant,seed=str(seed),**{f'{i}_to_{k}':int(cm[i,k]) for i in range(3) for k in range(3)}))
                percut.append(pd.DataFrame(dict(tool=tool,method=method,variant=variant,seed=str(seed),cut=ref.run,signal_row=ii,truth=yy,pred=pp)))
    frame=pd.DataFrame(stats)
    def save(d,p):d.to_csv(HERE/p,index=False,encoding='utf-8-sig',float_format='%.10g')
    save(frame,'逐刀逐种子.csv');save(pd.DataFrame(cms),'混淆计数.csv');save(pd.DataFrame(bounds),'分界证据.csv');save(pd.DataFrame(checks),'生成数量核验.csv')
    out=pd.concat(percut,ignore_index=True);out.to_csv(HERE/'逐切次预测.csv.gz',index=False,compression='gzip',encoding='utf8')
    frame['training']=np.where(frame.seed=='real','real','generated');mcols=['acc','macro','early','middle','late']
    cutters=frame.groupby(['method','variant','training','tool'])[mcols].mean().reset_index()
    save(cutters,'逐刀种子均值.csv');overall=cutters.groupby(['method','variant','training'])[mcols].mean().reset_index();save(overall,'总体结果.csv')
    reread=pd.read_csv(HERE/'逐切次预测.csv.gz',dtype={'seed':str});records=reread[(reread.variant=='full')&(reread.seed!='real')].copy()
    records['correct']=records.truth==records.pred;checks={}
    for method,v in records.groupby('method'):
        assert len(v)==2835 and not v.duplicated(['tool','cut','seed']).any()
        ct=v.groupby(['tool','seed']).correct.agg(['sum','size','mean']);assert (ct['size']==315).all() and len(ct)==9
        acc=float(100*ct.groupby(level='tool')['mean'].mean().mean());expected=overall[(overall.method==method)&(overall.variant=='full')&(overall.training=='generated')].iloc[0]
        np.testing.assert_allclose(acc,expected.acc,rtol=0,atol=1e-10)
        checks[method]=dict(correct=int(ct['sum'].sum()),total=int(ct['size'].sum()),accuracy=acc,meets_95=acc>=95)
    dump(HERE/'复算核验.json',dict(minimum_correct=2694,by_method=checks,records_sha256=sha(HERE/'逐切次预测.csv.gz'),inputs=sha(HERE/'scoring_inputs.json')))
    print(overall[(overall.variant=='full')].round(3).to_string(index=False));print(cutters.query("method=='metric' and variant=='full' and training=='generated'").round(3).to_string(index=False));print(pd.DataFrame(bounds).query("method=='metric'").round(3).to_string(index=False))


if __name__=='__main__':score()
