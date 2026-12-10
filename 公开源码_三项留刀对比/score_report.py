"""Verify sealed predictions before opening target labels and calculate paired metrics."""
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from common import CACHE, OLD, ROOT, SEEDS, SETS, WORK, digest, dump, read, upstream, valid
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

METHODS=['原方案','CASS','Flore','DFD']
METRICS=['准确率','Macro-F1','晚期召回率']
READOUT={'校准前':'direct','校准后':'confirmed_primary'}
TRUTH={'M2':WORK/'多机床铣削磨损_M2/one_slice_per_run/per_tool_wear_stage_labels.csv',
       'PHM':WORK/'PHM2010_四组跨刀消融/prepared/cuts.csv'}

def csv(table,name):
    table.to_csv(ROOT/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.9f')

def metrics(y,p):
    cm=confusion_matrix(y,p,labels=[0,1,2])
    assert cm.sum()==len(y) and (cm.sum(1)>0).all()
    recalls=100*cm.diagonal()/cm.sum(1)
    values=[accuracy_score(y,p)*100,f1_score(y,p,average='macro',labels=[0,1,2])*100,
            recall_score(y,p,labels=[2],average='macro')*100]
    np.testing.assert_allclose(values,[100*cm.trace()/cm.sum(),
                              (200*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(),recalls[2]])
    return {**dict(zip(METRICS,values)),'早期召回率':recalls[0],'中期召回率':recalls[1]}

def verify(datasets=SETS,methods=METHODS):
    receipt={}
    for ds in datasets:
        tools=SETS[ds]
        for h in tools:
            for s in SEEDS:
                for m in methods:
                    p=(OLD/'正式结果'/ds/str(h)/f'seed_{s}.npz' if m=='原方案' else
                       ROOT/'calibrated'/ds/str(h)/f'{m}_{s}.npz')
                    sign=read(p.with_suffix('.json'))
                    assert digest(p)==sign['sha256' if m=='CASS' else 'result']
                    if m=='原方案':
                        assert sign['reference_file_decisions_verified'] and sign['synthetic_by_stage'][:2]==[0,0]
                    elif m=='CASS':
                        origin=read((OLD/'正式结果'/ds/str(h)/f'seed_{s}.json'))
                        assert sum(i['kept'] for i in sign['donors'])==origin['synthetic_by_stage'][2]
                        assert sign['original_sha256']==origin['result']
                    else:
                        base=ROOT/'unified'/m/ds/f'held_{h}'/str(s)
                        assert sign['source_lock']==digest(base/'source_lock.json')
                        assert valid(base/'outer.npz') and sign['input_class_scores']==digest(base/'outer.npz')
                        lock=read(base/'source_lock.json')
                        assert h not in lock['source'] and set(lock['source'])==set(tools)-{h}
                        assert all(valid(base/f'from_{d}_{lock["normalization"]}.npz') for d in lock['source'])
                    receipt[ds,h,s,m]=(p,digest(p))
    return receipt

def table(df):
    fmt=lambda x:f'{x:.3f}' if isinstance(x,(np.floating,float)) else str(x)
    return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |',
             *['| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None)]])

def completed_dataset(ds,methods=METHODS):
    files=verify([ds],methods)
    assert len(files)==len(SETS[ds])*len(SEEDS)*len(methods)
    assert digest(TRUTH[ds])==read(OLD/'评分核验.json')['truth_files'][ds]
    truth=pd.read_csv(TRUTH[ds],usecols=['signal_row','stage_code','tool']).set_index('signal_row')
    rows=[]
    for (ds,h,s,m),(path,_) in files.items():
        local=truth[truth.tool==h].sort_index()
        with np.load(path) as z:
            np.testing.assert_array_equal(local.index,z['ids'])
            for name,key in READOUT.items():
                p=z[('A_' if m=='原方案' else '')+key]
                rows.append(dict(读出=name,方法=m,**metrics(local.stage_code.to_numpy(),p)))
    result=pd.DataFrame(rows).groupby(['读出','方法'],as_index=False)[METRICS].mean()
    print(table(result),flush=True)

def main():
    files=verify()
    assert len(files)==72
    replay=read(ROOT/'CASS重放核验.json')
    assert len(replay)==18
    for (ds,h,s,m),(_,sha) in files.items():
        if m=='CASS':
            assert replay[f'{ds}/{h}/{s}']==sha
    srcs=read(ROOT/'source_files.json')
    for e in srcs:
        upstream(e['method'],e['file'])
    basis=read(OLD/'评分核验.json')
    rows,by_file,changes=[],[],[]
    for ds,tools in SETS.items():
        assert digest(TRUTH[ds])==basis['truth_files'][ds]
        ground=pd.read_csv(TRUTH[ds],usecols=['file','tool','signal_row','run','stage_code']).set_index('signal_row').sort_index()
        for h in tools:
            tool=('T' if ds=='M2' else 'C')+str(h)
            target=ground[ground.tool==h]
            y=target.stage_code.to_numpy()
            for s in SEEDS:
                for loc,k in READOUT.items():
                    ref=None
                    record=dict(数据集=ds,测试刀=tool,种子=s,读出=loc)
                    wide=target[['file','run','stage_code']].reset_index().copy()
                    for field,value in record.items():
                        wide[field]=value
                    for m in METHODS:
                        with np.load(files[ds,h,s,m][0]) as z:
                            np.testing.assert_array_equal(z['ids'],target.index)
                            pred=z[('A_' if m=='原方案' else '')+k].astype(int)
                        assert len(pred)==len(y) and np.isin(pred,[0,1,2]).all()
                        wide[m]=pred
                        rows.append(dict(**record,方法=m,**metrics(y,pred)))
                        if m=='原方案':
                            ref=pred
                        else:
                            changes.append(dict(**record,对照=m,文件数=len(pred),
                              判决不同=int((pred!=ref).sum()),仅原方案正确=int(((ref==y)&(pred!=y)).sum()),
                              仅对照正确=int(((ref!=y)&(pred==y)).sum())))
                    by_file.append(wide)
    df=pd.DataFrame(rows)
    csv(df,'逐刀逐种子')
    csv(pd.concat(by_file,ignore_index=True),'逐文件预测')
    csv(pd.DataFrame(changes),'逐刀改判')
    by_tool=df.groupby(['数据集','读出','测试刀','方法'],as_index=False)[METRICS].mean()
    csv(by_tool,'逐刀均值')
    overall=by_tool.groupby(['数据集','读出','方法'],as_index=False,sort=False)[METRICS].mean()
    old=pd.read_csv(OLD/'总体指标.csv')
    for r in overall[overall['方法']=='原方案'].to_dict('records'):
        expected=old[(old['数据集']==r['数据集'])&(old['读出']==r['读出'])&(old['方案']=='原方案')].iloc[0]
        np.testing.assert_allclose([r[k] for k in METRICS],expected[METRICS].to_numpy(dtype=float),atol=5e-8,rtol=0)
    ordering={v:i for i,v in enumerate(METHODS)}
    overall['顺序']=overall.方法.map(ordering)
    overall=overall.sort_values(['数据集','读出','顺序']).drop(columns='顺序').reset_index(drop=True)
    csv(overall,'总体指标')
    differences=[]
    for (ds,loc),g in overall.groupby(['数据集','读出']):
        indexed=g.set_index('方法')[METRICS]
        for m in METHODS[1:]:
            delta=indexed.loc['原方案']-indexed.loc[m]
            detail=by_tool[(by_tool.数据集==ds)&(by_tool.读出==loc)].pivot(index='测试刀',columns='方法',values='准确率')
            direction=np.sign((detail['原方案']-detail[m]).round(8))
            differences.append(dict(数据集=ds,读出=loc,对照=m,**delta.to_dict(),
                                    准确率胜刀数=int((direction>0).sum()),
                                    持平刀数=int((direction==0).sum()),负刀数=int((direction<0).sum())))
    delta=pd.DataFrame(differences)
    csv(delta,'原方案减对照')
    nchanged=pd.DataFrame(changes).groupby(['数据集','读出','对照'],as_index=False)[['判决不同','仅原方案正确','仅对照正确']].sum()
    csv(nchanged,'判决差汇总')
    selections=[]
    for ds,tools in SETS.items():
        for h in tools:
            for s in SEEDS:
                for m in ('Flore','DFD'):
                    lock=read(ROOT/'unified'/m/ds/f'held_{h}'/str(s)/'source_lock.json')
                    maximum=max(lock['source_macro_f1'])
                    ep=lock['selected_epoch']
                    assert lock['source_macro_f1'][lock['grid'].index(ep)]==maximum
                    selections.append(dict(数据集=ds,测试刀=('T' if ds=='M2' else 'C')+str(h),种子=s,
                                       方法=m,源刀='/'.join(map(str,lock['source'])),入选轮数=ep,
                                       互验最高轮数=max(lock['grid']),源刀互验MacroF1百分比=100*maximum))
    csv(pd.DataFrame(selections),'源刀选轮')
    comparisons=[]
    for ds in SETS:
        sel=delta[(delta.数据集==ds)&(delta.对照=='CASS')].set_index('读出')
        cnt=nchanged[(nchanged.数据集==ds)&(nchanged.读出=='校准后')&(nchanged.对照=='CASS')].iloc[0]
        total=sum(len(x) for x in by_file if x.数据集.iat[0]==ds and x.读出.iat[0]=='校准后')
        comparisons.append(f"- {ds} 在相同分类器下，原方案相对 CASS 的准确率在校准前相差 "
                           f"{sel.loc['校准前','准确率']:+.3f} 个百分点，校准后相差 "
                           f"{sel.loc['校准后','准确率']:+.3f} 个百分点。校准后 {int(total):,} 次文件预测中"
                           f"有 {int(cnt['判决不同']):,} 次判决不同。")
    packages={s:version(s) for s in ['numpy','pandas','scipy','scikit-learn','torch','keras','geomloss']}
    dump(ROOT/'核验.json',dict(outer_predictions=len(files),new_outer_fits=54,
        cutters={k:list(v) for k,v in SETS.items()},seeds=SEEDS,python=platform.python_version(),packages=packages,
        labels={k:digest(p) for k,p in TRUTH.items()},source_manifest=digest(ROOT/'source_files.json'),
        cass_exact_replays=len(replay),
        sealed={f'{ds}/{h}/{s}/{m}':sha for (ds,h,s,m),(_,sha) in files.items()},
        scripts={p.name:digest(p) for p in ROOT.glob('*.py')}))
    notes=(ROOT/'方法说明.md').read_text(encoding='utf8')
    report=('# M2 与 PHM 的三项公开代码对照实验\n\n'+
            '原方案保留磨损曲线引导插值和两阶段残差修正，仅增强晚期。下表单位为 %。每把刀的每个种子先在全部留出文件上评分，再对三个种子和三把刀等权平均。\n\n'+
            '## 同一分类器下的增强对照\n\n'+'\n'.join(comparisons)+'\n\n## 总体结果\n\n'+table(overall)+'\n\n## 原方案减去对照\n\n'+
            '差值单位为百分点。胜、平、负按每把独立测试刀的三个种子平均准确率判定。\n\n'+table(delta)+
            '\n\n## 逐文件差异\n\n下表逐刀、逐种子累计，同一物理文件在三个种子下重复计数。\n\n'+
            table(nchanged)+'\n\n'+notes+'\n')
    (ROOT/'实验报告.md').write_text(report,encoding='utf8')
    print(table(overall),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--sealed-dataset',choices=SETS)
    args=parser.parse_args()
    if args.sealed_dataset:
        completed_dataset(args.sealed_dataset)
    else:
        main()
