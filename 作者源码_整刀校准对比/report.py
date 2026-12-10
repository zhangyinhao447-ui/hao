"""Open held-cutter optical labels only after both methods have produced every locked prediction."""
import ast
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from original_hi import ROOT, UP, FOLD, digest, dump
from original_cd import SCRIPT, PACKAGE
from unified import SETS,SEEDS,CACHE

METHODS=('完整方案','Hi-MDTCN','CDAGAN')
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def get_predictions():
    inputs={}; evidence={}
    for ds,cuts in SETS.items():
        for held in cuts:
            dest=ROOT/'calibrated'/ds/str(held)
            ours=dest/'ours.npz'
            assert digest(ours)==read(ours.with_suffix('.json'))['predicted']
            with np.load(ours) as f:
                ids=f['test']
                for s in SEEDS:
                    inputs[ds,held,s,'完整方案']=(ids,f[f'direct_{s}'],f[f'confirmed_primary_{s}'])
            for m in METHODS[1:]:
                for s in SEEDS:
                    p=dest/(m+'_'+str(s)+'.npz')
                    meta=read(p.with_suffix('.json'))
                    assert digest(p)==meta['result']
                    folder=ROOT/'unified'/m/ds/f'held_{held}'/str(s)
                    assert digest(folder/'outer.npz')==meta['input_class_scores']
                    assert digest(folder/'source_lock.json')==meta['source_lock']
                    lock=read(folder/'source_lock.json')
                    assert set(lock['source'])==set(cuts)-{held}
                    with np.load(p) as f,np.load(folder/'outer.npz') as outer:
                        np.testing.assert_array_equal(ids,f['ids'])
                        np.testing.assert_array_equal(ids,outer['ids'])
                        raw=outer[lock['head']+'_'+str(lock['selected_epoch'])].argmax(1)
                        np.testing.assert_array_equal(raw,f['direct'])
                        inputs[ds,held,s,m]=(ids,f['direct'],f['confirmed_primary'])
                    evidence[f'{ds}_{held}_{s}_{m}']=dict(dataset=ds,method=m,prediction=meta['result'],
                        source_lock=meta['source_lock'],epoch=lock['selected_epoch'],head=lock['head'])
    assert len(inputs)==54 and len(evidence)==36
    return inputs,evidence

def measures(y,p):
    cm=confusion_matrix(y,p,labels=[0,1,2]); n=cm.sum()
    tp=cm.diagonal()
    f=2*tp/np.maximum(1,cm.sum(0)+cm.sum(1))
    recall=tp/cm.sum(1)
    return dict(准确率=100*tp.sum()/n,**{'Macro-F1':100*f.mean()},
                早期召回率=100*recall[0],中期召回率=100*recall[1],晚期召回率=100*recall[2])

def table_md(df):
    rows=[list(df.columns)]+df.values.tolist()
    def fmt(v):
        return f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v)
    def row(a):
        return '| '+' | '.join(map(fmt,a))+' |'
    return '\n'.join([row(rows[0]),row(['---']*len(rows[0]))]+[row(v) for v in rows[1:]])

def run():
    outputs,evidence=get_predictions()
    refs={'PHM':ROOT.parent/'PHM2010_四组跨刀消融/prepared/cuts.csv',
          'M2':ROOT.parent/'多机床铣削磨损_M2/one_slice_per_run/per_tool_wear_stage_labels.csv'}
    scores=[]; examples=[]; gaps=[]; enhancement=[]
    for ds,tools in SETS.items():
        meta=read(CACHE/f'{ds}_manifest.json')
        assert digest(refs[ds])==meta['meta_sha'] and digest(meta['force_path'])==meta['waves_sha']
        truth=pd.read_csv(refs[ds]).sort_values('signal_row').set_index('signal_row')
        for h in tools:
            group=truth[truth.tool==h]
            y,ids=group.stage_code.to_numpy(),group.index.to_numpy()
            with np.load(ROOT/'calibrated'/ds/str(h)/'ours.npz') as archive:
                measured=archive['confirmed_primary_real']
                for s in SEEDS:
                    enhancement.append(dict(数据集=ds,刀=h,种子=s,仅实测准确率=measures(y,measured)['准确率'],
                                       仅实测F1=measures(y,measured)['Macro-F1'],
                                       逐文件改变数=int(np.sum(measured!=archive[f'confirmed_primary_{s}']))))
            for s in SEEDS:
                frame=pd.DataFrame(dict(数据集=ds,留出刀=h,种子=s,行号=ids,文件=group.file.to_numpy(),真值=y))
                our=outputs[ds,h,s,'完整方案'][2]
                for method in METHODS:
                    rows,raw,cal=outputs[ds,h,s,method]
                    np.testing.assert_array_equal(ids,rows)
                    for stage,p in [('直接分类',raw),('整刀校准',cal)]:
                        assert len(p)==len(y) and set(np.unique(p)).issubset({0,1,2})
                        scores.append(dict(数据集=ds,留出刀=h,种子=s,方法=method,判决方式=stage,**measures(y,p)))
                        frame[method+'_'+stage]=p
                    if method!='完整方案':
                        gaps.append(dict(数据集=ds,留出刀=h,种子=s,基线=method,
                            准确率差=measures(y,our)['准确率']-measures(y,cal)['准确率'],
                            **{'Macro-F1差':measures(y,our)['Macro-F1']-measures(y,cal)['Macro-F1']},
                            本方法独对=int(np.sum((our==y)&(cal!=y))),基线独对=int(np.sum((cal==y)&(our!=y))),
                            预测分歧=int(np.sum(our!=cal)),文件数=len(y)))
                examples.append(frame)
    scores=pd.DataFrame(scores); gaps=pd.DataFrame(gaps)
    totals=scores.groupby(['数据集','方法','判决方式'],sort=False)[['准确率','Macro-F1','早期召回率','中期召回率','晚期召回率']].mean().reset_index()
    gg=gaps.groupby(['数据集','基线'],sort=False)[['准确率差','Macro-F1差']].mean().reset_index()
    for df,name in [(scores,'逐刀逐种子.csv'),(gaps,'逐刀逐种子配对差.csv'),(totals,'总表.csv'),(gg,'校准后差距.csv'),(pd.concat(examples),'逐文件预测.csv')]:
        df.to_csv(ROOT/name,index=False,encoding='utf-8-sig',float_format='%.9f')
    original=[]
    native_checks={}
    for h,v in [(6,93.02),(1,91.43),(4,93.65)]:
        d=ROOT/'original/Hi-MDTCN'/f'c{h}'
        orig=read(d/'published_checkpoint.json')
        fresh=read(d/'fresh.json')
        assert round(100*orig['accuracy'],2)==v
        cm=np.array(orig['confusion']); tp=cm.diagonal()
        native_values=np.r_[tp.sum()/cm.sum(),(tp/cm.sum(0))[:2],tp[2]/cm.sum(1)[2],cm[:2,:2].sum()/cm[:2].sum()]
        paper_values=pd.read_csv(UP/FOLD[h]/'metrics_table.csv').iloc[:,2].to_numpy(dtype=float)
        np.testing.assert_allclose(native_values,paper_values,rtol=0,atol=.000051)
        native_checks[h]=dict(publisher_indicators_verified=5)
        predfile=pd.read_csv(UP/FOLD[h]/'results.csv')
        if len(predfile)==315:
            with np.load(d/'published_checkpoint.npz') as a:
                native_checks[h]['released_file_predictions_equal']=int((predfile.Pred==a['hard']).sum())
                np.testing.assert_array_equal(predfile['True'],a['truth'])
                np.testing.assert_array_equal(predfile.Pred,a['hard'])
        original.append(dict(刀具='C'+str(h),论文准确率=v,原权重复算=100*orig['accuracy'],从头训练=100*fresh['accuracy']))
    original=pd.DataFrame(original)
    cd=read(ROOT/'original/CDAGAN/replay.json')
    from scipy.io import loadmat
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score
    assert digest(SCRIPT)==cd['source']
    cd_protocol={}
    prior_code=ROOT.parent/'方案1/代码/CDAGAN材料/RunOnServer/Fun5_ourMathodACGAN.py'
    matching_defs=[]
    if prior_code.is_file():
        def definitions(path):
            tree=ast.parse(path.read_text(encoding='utf-8-sig'))
            return {n.name:ast.dump(n) for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
        archive_defs=definitions(prior_code)
        trained_defs=definitions(SCRIPT)
        matching_defs=[k for k in ['Generator','Discriminator','selfattention','weights_init','compute_covariance','coral']
                       if trained_defs[k]==archive_defs.get(k)]
        assert len(matching_defs)==6
    data=next((p for p in [PACKAGE/'data',ROOT/'upstream/CDAGAN_local/data',SCRIPT.parent.parent/'data']
               if all((p/name).is_file() for name in cd['data'])),None)
    if data is not None:
        assert all(digest(data/name)==sha for name,sha in cd['data'].items())
    with np.load(ROOT/'original/CDAGAN/all_test.npz') as tc:
        for idx,speed in enumerate(('2000','2600','3200')):
            truth=tc['y'+speed]
            pred=tc['p'+speed].argmax(1)
            assert len(truth)==cd[speed]['n']
            assert np.isclose(np.mean(pred==truth),cd[speed]['accuracy'])
            assert np.isclose(f1_score(truth,pred,average='macro'),cd[speed]['macro_f1'])
            cd_protocol[speed]=dict(train=cd['train_counts'][idx],test=len(truth),
                                    native_label_file_checked=bool(data),included_classes=np.unique(truth).tolist())
            if data is not None:
                labels=loadmat(data/('Data_512_'+speed+'.mat'))['labMat_X'][0]
                selected=loadmat(data/('Data_SelectIndex_'+speed+'.mat'))['selectInd_X'][0]
                pairs=np.concatenate([np.column_stack((g.ravel()[r.ravel()==1],np.flatnonzero(r==1))) for g,r in zip(labels[:3],selected[:3])])
                train,test=train_test_split(pairs,test_size=.3,random_state=7,shuffle=True)
                np.testing.assert_array_equal(test[:,0],truth)
                assert len(train)==cd['train_counts'][idx]
    cd_short=pd.DataFrame([dict(转速=k,实测测试频谱数=cd[k]['n'],准确率=cd[k]['accuracy']*100,**{'Macro-F1':cd[k]['macro_f1']*100}) for k in ('2000','2600','3200')])
    stage=scores[scores.判决方式=='整刀校准'].groupby(['数据集','留出刀','方法'])['准确率'].mean().unstack().reset_index()
    stage['留出刀']=[('T' if ds=='M2' else 'C')+str(h) for ds,h in zip(stage.数据集,stage.留出刀)]
    counts=pd.DataFrame(list(evidence.values())).groupby(['dataset','method','head']).size().rename('外层选中次数').reset_index()
    counts=counts.rename(columns={'dataset':'数据集','method':'方法','head':'配置'})
    real_only=pd.DataFrame(enhancement).groupby('数据集').agg(同后端无增强准确率=('仅实测准确率','mean'),
                 无增强宏平均F1=('仅实测F1','mean'),
                 三刀三种子判决变化总数=('逐文件改变数','sum')).reset_index()
    ours=totals[totals.判决方式=='整刀校准'].set_index(['数据集','方法'])
    for ds,(acc,f1) in {'PHM':(95.132275,94.911540),'M2':(95.701628,91.466815)}.items():
        np.testing.assert_allclose(ours.loc[(ds,'完整方案'),['准确率','Macro-F1']].to_numpy(dtype=float),[acc,f1],atol=.00001,rtol=0)
    # Count only differences in the PHM label definitions, never mix native and transferred scores.
    phm=pd.read_csv(refs['PHM'])
    native=(phm.run.to_numpy()>50).astype(int)+(phm.run.to_numpy()>175).astype(int)
    n_diff=int(np.sum(native!=phm.stage_code.to_numpy()))
    sha=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()
    checks=pd.concat(examples,ignore_index=True)
    groupby=checks.groupby(['数据集','留出刀','种子'])
    constant=groupby['CDAGAN_直接分类'].agg(['nunique','min','max'])
    assert len(constant)==18 and (constant['nunique']==1).all()
    assert (constant.loc['M2','min']==1).all() and (constant.loc['PHM','min']==1).sum()==2
    c6=checks[(checks.数据集=='PHM')&(checks.留出刀==6)]
    for base in METHODS[1:]:
        np.testing.assert_array_equal(c6[base+'_整刀校准'],c6['完整方案_整刀校准'])
    overview=[]
    for ds in ('M2','PHM'):
        candidates=ours.loc[ds].loc[list(METHODS[1:])]
        parts=[]
        for col in ('准确率','Macro-F1'):
            best=candidates[col].idxmax()
            diff=ours.loc[(ds,'完整方案'),col]-candidates.loc[best,col]
            parts.append(f'{col}相对 {best} {diff:+.3f} 个百分点')
        overview.append(ds+' 在各基线分别接入同一整刀校准后，'+'，'.join(parts)+'。')
    text=[
        '# 作者代码核验与相同整刀校准对比','',*overview,'',
        '## 原协议复现','',
        'Hi-MDTCN 由论文第 5 节直接链接至作者仓库。原权重从 945 个原始七通道文件重新推理。从头训练沿用各折作者入口、候选轮次、训练随机种子、优化器和选权重规则。为避免反复读取相同 CSV，逐样本缓存作者 Dataset 输出，数据加载使用单进程。原代码三个折均用被留出的刀作验证、调节学习率并挑选权重。三把刀固定按 50、175 道划分。正文表 4 报告均值 92.70%。[论文](https://www.mdpi.com/1424-8220/25/24/7603) · [固定提交](https://github.com/2023AIOT/Hi-MDTCN/tree/'+sha+')','',
        table_md(original),'',
        f'按本研究逐刀磨损曲线划分后，PHM 共有 {n_diff}/945 个文件的类别与该论文不同。','',
        'CDAGAN 使用项目中署名 hjl 的独立材料包 code_CDAGAN.py，使用其真实 512 维频谱及三套筛选索引。脚本注释时间为论文发表后，公开出版页未给出可核验的该脚本版本标识，另一个同名公开仓库研究医学图像。材料包运行原始三转速内 70%/30% 划分、默认 100 轮、每批 64、随机拆分 7、PyTorch 种子 999，另固定作者未固定的 NumPy 种子为 999。原脚本的评估会丢弃尾批、混入合成分类指标并保持训练模式。下数用最后模型 eval 模式覆盖所有实测测试样本，直接汇报分类。未建立与原论文某张表数值的一一对应。[原论文](https://doi.org/10.1016/j.ymssp.2024.111288) · [同名医学仓库](https://github.com/zhx-hebut/CDAGAN)','',
        table_md(cd_short),'',f'材料包原日志最后一次测试的实测 AccT 为 {100*cd["native_last_test_real_accuracy"]:.3f}%。这三个原始工况均有带标签样本参加训练，原分类为完好、磨损、断刀。','',
        *(['同项目 2022 年 RunOnServer 实验脚本的生成器、判别器、注意力、初始化、协方差与 CORAL 六个定义，经 Python 语法树逐项核对，均与本次调用的代码完全相同。此项核验能追溯本地网络实现，公开论文资料仍缺少版本号与实验表格的对应关系。',''] if matching_defs else []),
        '## 统一输入、训练和整刀识别','',
        'M2、PHM 每个文件用相同三轴中央窗 4096 点、25 kHz 输入两种分类器及本方法。采用同一逐刀光学磨损阶段、两源一目标、三个随机种子。每折从两把源刀分别训练并预测另一把源刀，按两次验证的等权准确率选择轮次及输入归一化或分类头，平局看 Macro-F1 再取较早轮次。最后在全部源文件重新训练。目标刀文件匿名且打乱，不把目标加工次序、磨损或阶段送入模型。','',
        'Hi-MDTCN 直接调用仓库网络，保留 50 个时间段、力通道的 1600 Hz 低通和层级卷积。统一输入将未观测的振动和声发射输入置零，4096 点末端补 4 点，源刀互验比较逐文件归一化与源训练集逐轴标准化。候选 5–30 轮。学习率按训练损失调节。','',
        'CDAGAN 从材料包原文件载入生成器、注意力判别器、权重初值和 CORAL 定义。三轴的带符号直流及分频幅值共同组成单个 512 维输入。归一化仅据训练源刀拟合。两把有标签源刀及无标签目标刀对应原网络的三个域。目标域实测样本仅参加真伪训练，三域的合成类标可用。沿用原代码在生成域嵌入上计算 CORAL、类别交叉熵接辅助头 softmax 的实现。源刀互验比较目标头、源头均值和三头均值。候选 10、20、40、60、80、100 轮。一把内层源刀按阶段分成两个互斥数据流，以满足原网三个域槽位。','',
        '各方法自己的三类分数和硬判决进入同一整刀判决入口。沿用相同的信号排序、变化点证据、源刀光学曲线、切入切出观测、阶段时长、重复波形处理和候选网格。下游决策规则对各基线以本方法相同的源刀互验重新选择。共享几何与源刀先验有本方法的张量特征，故校准后的基线属于更换分类头的组合对比。直接分类只取每个文件的头部输出。三个种子等权、三把刀等权，均为离线整刀评价。','',
        '三个方法共用 D 事先在源刀锁定的张量坐标、变化点证据权重和磨损先验。对每个基线单独做源刀互验，重选进退刀观测与分界的混合权重、阶段时长和局部排序规则。CDAGAN 按原生成器均匀抽取三个类别，完整方案沿用仅晚期增强。','',
        '完整方案的“直接分类”取当前 D 中共享张量和阶段适配后的逐文件判决，此时源刀磨损曲线已参与上游适配；其位置早于整刀排序和分界解码。它与历史 A/B/C/D 消融的 C 组取值位置不同。下表指标均为百分数。','',
        table_md(totals),'','### 本方法减去同样校准的基线','',table_md(gg),'',
        '表中差值单位为百分点。逐文件统计同时记录本方法独对、基线独对以及预测意见不同的文件数。每个数据集有三把独立留出刀，重复初始化用于衡量训练随机性。两套数据此前均参与过本方法的开发；差距反映这六把刀上的结果。','',
        table_md(stage),'','### 同后端无增强核对','',
        '由同一归档与本次回放读取，变化数按刀与种子累计；同一实测文件可以在多个种子中出现。', '',table_md(real_only),'',
        'PHM 的 C6 中，三个种子下三种方法每个文件的最终判决均相同，均为 315 个中判对 297 个。M2 的完整方案在接入后端前、后的准确率分别为 96.432% 和 95.702%，宏平均 F1 分别为 93.757% 和 91.467%。在该数据集的完整方案中，这一校准也有代价。','',
        'CDAGAN 迁移后的直接输出在每把测试刀、每个种子内均只预测一个阶段。M2 的九次均报中期，PHM 的九次中两次报中期、七次报晚期。整刀判决仍可使用独立的物理排序、源刀观测和分界候选。校准后分数应解读为组合系统性能。相同后端的三刀均值不能单独识别 GAN 的增益。','',
        '### 源刀选择的配置','',table_md(counts),'',
        '## 核验','',
        '六个留刀折的本方法原始中间输出和最终输出均与归档逐文件完全一致。基线直接分类逐文件等于独立训练输出的 argmax。校准只接入本基线在两次源刀互验及外层测试的分数，各方法共享物理排序与观测。每折以两种打乱顺序核对物理特征与排序，同一波形可交换。','',
        '材料包路径在实验期间失去访问。续跑使用与实训脚本 SHA-256 逐字节相同的副本。M2 的 CDAGAN/T4 校准调用原决策函数，并读取先前封存的同折张量坐标和观测。在 Hi-MDTCN/T4 三个种子和 CDAGAN/T5 的种子 42 上，此回放与完整入口的全部七组数组、各项源刀选参记录逐项一致。'+
        ('六个原始 MAT 的哈希和拆分标签已复查。' if data is not None else '原 CDAGAN 三转速的六个 MAT 当前未在实验路径中找到。训练时已保存文件哈希，本次核对以原运行保存的 3,764 个实测测试标签和分数重算准确率、Macro-F1。M2、PHM 的统一输入仍可逐文件核对。'),'']
    (ROOT/'实验报告.md').write_text('\n'.join(text),encoding='utf8')
    import platform,scipy,sklearn,torch
    dump(ROOT/'核验.json',dict(repo_commit=sha,local_cd_sha256=digest(SCRIPT),outer_fits=36,
         original_hi_native_checks=native_checks,cd_package_split_verified=cd_protocol,
         cd_historical_archive_matching_definitions=matching_defs,
         cd_original_input_hashes=cd['data'],cd_native_predictions_sha=digest(ROOT/'original/CDAGAN/all_test.npz'),
         versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'),
         scripts={p.name:digest(p) for p in ROOT.glob('*.py')},
         per_dataset_cutter_seeds=9,phm_native_label_disagreements=n_diff,output_hashes={p.name:digest(p)
         for p in ROOT.glob('*.csv')},evidence=evidence))
    print(totals.to_string(index=False)); print(gg.to_string(index=False)); print(stage.to_string(index=False))

if __name__=='__main__':
    run()
