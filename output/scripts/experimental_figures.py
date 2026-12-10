# -*- coding: utf-8 -*-
"""Reproduce the evidence plots directly from archived M2 real signals and matched evaluations."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from template_xml import ROOT,OUT
sys.path.insert(0,str(ROOT/'多机床铣削磨损_M1'))
from prepare_m1_slices import published_vector, DATA, FS
M2=ROOT/'多机床铣削磨损_M2'; BASE=M2/'one_slice_per_run'
RESULT=M2/'全量源刀早晚期生成/仅三均值输入第二阶段/results'
FIG=OUT/'figures/实测与实验'
def result_table(policy='natural',mode='uda'):
    t=pd.read_csv(RESULT/'总体指标.csv')
    t=t.loc[(t.policy==policy)&(t['mode']==mode)]
    return t.set_index('arm')
def figures():
    FIG.mkdir(parents=True,exist_ok=True)
    font=next((v for v in ['Microsoft YaHei','SimHei','SimSun'] if any(t.name==v for t in font_manager.fontManager.ttflist)),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'font.size':10.5,'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,
                         'axes.edgecolor':'#58636e','axes.linewidth':.7,'xtick.major.size':2.6,'ytick.major.size':2.6,'svg.fonttype':'none'})
    meta=pd.read_csv(BASE/'per_tool_wear_stage_labels.csv')
    means=np.load(BASE/'force_means.npy');assert (len(meta),means.shape)==(2784,(2784,3))
    for j in range(3):meta['F'+'xyz'[j]]=means[meta.signal_row,j]
    knots=json.loads((BASE/'turnpoints.json').read_text('utf8'))
    counts=meta.groupby(['tool','stage_code']).size().unstack();assert counts.values.tolist()==[[39,676,213],[39,713,176],[36,696,196]]
    row=meta.loc[(meta.tool==4)&(meta.run==12)].iloc[0]
    raw=(DATA/row.file).read_bytes();assert hashlib.sha256(raw).hexdigest()==row.sha256
    f=np.column_stack([published_vector(raw,'force_sensor_'+a) for a in 'xyz'])
    start,end=int(row.start_sample),int(row.stop_sample_exclusive)
    segment=f[start:end];assert len(segment)==4096 and np.allclose(segment.mean(0),means[row.signal_row],atol=1e-3,rtol=1e-4)
    cols=['#24508e','#cc741f','#43876a']; axesname=['Fx','Fy','Fz']
    def save(fig,key):
        fig.savefig(FIG/(key+'.svg'),facecolor='white')
        fig.savefig(FIG/(key+'.png'),dpi=260,facecolor='white');plt.close(fig)
    def xy(ax,x,y):
        ax.set_xlabel(x,labelpad=2);ax.set_ylabel(y,labelpad=2)
        ax.tick_params(pad=2);ax.grid(axis='y',lw=.4,color='#d8dce1');ax.set_axisbelow(True)
    fig,ax=plt.subplots(figsize=(4.65,3.35))
    ix=np.arange(0,len(f),max(1,len(f)//7200))
    for j in range(3):ax.plot(ix/FS, f[ix,j],color=cols[j],lw=.52,label=axesname[j])
    ax.axvspan(start/FS,end/FS,color='#99552b',alpha=.22,label='选取片段')
    xy(ax,'加工记录时间（s）','切削力（N）');ax.legend(ncol=2,fontsize=8,loc='upper right',framealpha=.93)
    fig.subplots_adjust(left=.17,right=.98,top=.96,bottom=.17);save(fig,'完整记录与选段')
    fig,ax=plt.subplots(figsize=(3.8,3.05));stage=['早期','中期','晚期'];loc=np.arange(3);off=.24
    for j in range(3):
        b=ax.bar(loc+(j-1)*off,counts.iloc[:,j],off*.92,label=stage[j],color=cols[j])
        ax.bar_label(b,padding=1,fontsize=7.3)
    ax.set_xticks(loc,['T4','T5','T6']);ax.set_ylim(0,850);xy(ax,'刀具','加工文件数');ax.legend(loc='upper center',ncol=3,frameon=False,fontsize=8,columnspacing=.7)
    fig.subplots_adjust(left=.18,right=.99,top=.98,bottom=.19);save(fig,'三刀各阶段文件数')
    fig,ax=plt.subplots(figsize=(4.1,2.95))
    for j,(t,part) in enumerate(meta.groupby('tool')):
        ax.plot(part.cumulated_tool_contact_time,part.wear,lw=1.65,label='T'+str(t),color=cols[j])
        kt=knots[str(t)];ax.scatter(kt['knot_contact_s'],kt['knot_wear_um'],s=38,marker=['o','s','^'][j],color=cols[j],edgecolors='black',lw=.5,zorder=4)
    xy(ax,'累计切削接触时间（s）','后刀面磨损宽度（μm）');ax.legend(ncol=3,loc='upper left',frameon=False,fontsize=8,columnspacing=.6)
    fig.subplots_adjust(left=.19,right=.98,top=.97,bottom=.2);save(fig,'磨损曲线与分界')
    fig,axs=plt.subplots(3,1,figsize=(6.8,5.6),sharex=True)
    for j,ax in enumerate(axs):
        key='F'+'xyz'[j];pos=[];values=[];col=[]
        for tool in [4,5,6]:
            for k in range(3):
                values.append(meta.loc[(meta.tool==tool)&(meta.stage_code==k),key].to_numpy())
                pos.append((tool-4)*4+k+1);col.append(cols[k])
        bp=ax.boxplot(values,positions=pos,widths=.64,showfliers=True,patch_artist=True,manage_ticks=False,
                    flierprops=dict(marker='.',markersize=2.4,markerfacecolor='#78838c',markeredgewidth=0,alpha=.6),medianprops=dict(color='#202020',lw=1.1),
                    whiskerprops=dict(color='#53606b',linewidth=.8),capprops=dict(color='#53606b',linewidth=.8))
        for box,cc in zip(bp['boxes'],col):box.set_facecolor(cc);box.set_alpha(.82);box.set_linewidth(.6)
        ax.set_ylabel(axesname[j]+'（N）',fontsize=11);ax.grid(axis='y',color='#dfe3e7',lw=.5);ax.set_axisbelow(True);ax.tick_params(labelsize=9)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(cols,stage)],ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
    axs[-1].set_xticks([2,6,10],['T4','T5','T6']);axs[-1].set_xlabel('测试对象（每把刀 928 个实测文件）')
    fig.subplots_adjust(left=.16,right=.99,top=.9,bottom=.1,hspace=.24);save(fig,'分刀具分阶段三向平均力')
    for raw_flag in (True,False):
        fig,ax=plt.subplots(figsize=(3.55,2.8))
        y=segment if raw_flag else segment-segment.mean(0)
        # A 16 ms excerpt retains the individual cutting-force cycles on the small slide.
        pick=np.arange(400)
        for j in range(3):ax.plot(pick/FS*1000,y[pick,j],color=cols[j],lw=1.05,label=axesname[j])
        xy(ax,'片段内时间（ms）','切削力（N）' if raw_flag else '去均值切削力（N）')
        ax.legend(ncol=3,frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.0),columnspacing=.7)
        fig.subplots_adjust(left=.22,right=.98,top=.85,bottom=.23)
        save(fig,'稳定片三向力' if raw_flag else '同片段去均值')
    t=result_table()
    keys=['real','interp','single','two','res3'];names=['仅实测','纯插值','单阶段','原两阶段','力修正核心']
    fig,ax=plt.subplots(figsize=(4.65,3.65));xx=np.arange(5)
    for off,key,style,col,label in [(-.12,'accuracy','o','#214e86','准确率'),(.12,'macro_f1','s','#b66524','宏平均 F1')]:
        values=t.loc[keys,key].to_numpy()
        ax.scatter(xx+off,values,color=col,marker=style,s=32,label=label,zorder=4)
        for x,v in zip(xx+off,values):ax.text(x,v+(.43 if key=='accuracy' else -.49),f'{v:.2f}',ha='center',va='bottom' if key=='accuracy' else 'top',fontsize=8,color=col)
    ax.set_xticks(xx,names,rotation=15);ax.set_ylim(84.4,97.1);ax.set_yticks([86,88,90,92,94,96]);ax.set_xlim(-.57,4.64)
    xy(ax,'','三折等权均值（%）');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.09),ncol=2,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.14,right=.99,top=.91,bottom=.19);save(fig,'同条件增强对照')
    facts=dict(record=row.file,start=start,stop=end,frequency_Hz=FS,signal_row=int(row.signal_row),hash=row.sha256,
               axes=axesname,stage_counts=counts.values.tolist(),plot_records=len(meta),examples_samples=400,
               primary={key:{m:float(t.loc[key,m]) for m in ['accuracy','macro_f1']} for key in keys})
    (FIG/'绘图数据索引.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':figures()
