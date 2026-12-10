"""Paired comparison from archived per-tool scores. All labels are percentages."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


here=Path(__file__).resolve().parent
mpl.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"svg.fonttype":"none","font.size":10})
bytool=pd.read_csv(here/"逐刀效果.csv")
overall=pd.read_csv(here/"总体效果.csv").set_index("method")
fig,(left,right)=plt.subplots(1,2,figsize=(10.2,4.7),gridspec_kw={"width_ratios":[.95,1.25]})
colors=("#285b9c","#b15a17")
for ax in (left,right):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y",color="#dbe3eb",linewidth=.7)
    ax.set_axisbelow(True)
    ax.set_ylabel("%",rotation=0,ha="right")
    ax.yaxis.set_label_coords(-.035,1.006)
left.set_title("T4 召回率",loc="left",fontweight="bold",pad=20)
rows=bytool[bytool.held==4].set_index("method").loc[["old_E","old_H","guard_H"]]
for metric,label,col,marker in (("early","早期",colors[0],"o"),("late","晚期",colors[1],"s")):
    vals=rows[metric].to_numpy()
    left.plot(np.arange(3),vals,marker=marker,color=col,label=label,lw=2,ms=7)
    for i,v in enumerate(vals):
        left.annotate(f"{v:.2f}",(i,v),xytext=(0,8),textcoords="offset points",ha="center",color=col,fontsize=9)
left.set(xticks=[0,1,2],xticklabels=["无增强 E","原 H","修正 H"],ylim=(28,101),xlim=(-.29,2.28))
left.yaxis.set_major_locator(MultipleLocator(10))
right.set_title("M2 三刀等权平均",loc="left",fontweight="bold",pad=20)
data=overall.loc[["old_E","old_H","guard_wear","guard_single","guard_H"]]
for metric,label,col,mark,dx in (("acc","准确率",colors[0],"o",-.08),("macro","Macro-F1",colors[1],"s",.08)):
    values=data[metric].to_numpy()
    right.scatter(np.arange(len(data))+dx,values,marker=mark,color=col,s=42,label=label)
    for i,v in enumerate(values):
        right.annotate(f"{v:.2f}",(i+dx,v),xytext=(0,8),textcoords="offset points",ha="center",color=col,fontsize=8.3)
right.set(xticks=np.arange(5),xticklabels=["无增强 E","原 H","修正\n纯插值","修正\n单阶段","修正 H"],ylim=(82,99.6),xlim=(-.52,4.50))
right.yaxis.set_major_locator(MultipleLocator(4))
for ax in (left,right):
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.20),frameon=False,ncol=2)
fig.subplots_adjust(left=.065,right=.98,bottom=.29,top=.85,wspace=.30)
fig.savefig(here/"M2修正前后对比.png",dpi=200,bbox_inches="tight",pad_inches=.18)
fig.savefig(here/"M2修正前后对比.svg",bbox_inches="tight",pad_inches=.18)
plt.close(fig)
