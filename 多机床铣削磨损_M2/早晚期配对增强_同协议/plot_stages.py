"""Show paired M2 augmentation scores and where recall changes across the three tools."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
mpl.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"svg.fonttype":"none","font.size":10})
avg=pd.read_csv(here/"总体效果.csv").set_index(["arm","rule"])
tools=pd.read_csv(here/"逐刀效果.csv").set_index(["arm","rule","held"]).sort_index()
fig,(left,right)=plt.subplots(1,2,figsize=(11.1,4.7),gridspec_kw={"width_ratios":[1.18,1]})
arms=["wear","single","two","mono"]
for i,(rule,label,color,marker) in enumerate((("late","仅晚期","#737d88","o"),
        ("strict","早晚期，原判决","#276595","s"),("stage","早晚期，早期参与判决","#ad591a","D"))):
    a=[avg.loc[(arm,rule),"macro"] for arm in arms]
    left.scatter(a,np.arange(4)+.18*(i-1),s=54,marker=marker,color=color,label=label,zorder=3)
left.set(yticks=np.arange(4),yticklabels=["磨损插值","单阶段 GAN","两阶段 GAN","两阶段＋单调性"],ylim=(3.48,-.48),xlabel="三刀平均 Macro-F1（%）")
left.grid(axis="x",color="#d9e0e9",linewidth=.8)
left.set_axisbelow(True)
left.spines[["top","right","left"]].set_visible(False)
left.tick_params(length=0,pad=6)
left.set_title("各增强方法的跨刀表现",loc="left",fontweight="bold",pad=18)
left.legend(loc="upper center",bbox_to_anchor=(.5,-.20),frameon=False,ncol=2,fontsize=9)
metrics=["early_recall","middle_recall","late_recall"]
delta=(tools.loc[("mono","stage"),metrics].sort_index()-tools.loc[("mono","late"),metrics].sort_index()).to_numpy()
scale=max(abs(delta).max(),1.)
right.imshow(delta,cmap="RdBu",vmin=-scale,vmax=scale,aspect="auto")
right.set(xticks=np.arange(3),yticks=np.arange(3),xticklabels=["早期","中期","晚期"],yticklabels=["T4","T5","T6"])
right.tick_params(length=0,pad=8)
right.set_title("完整方案的召回率变化",loc="left",fontweight="bold",pad=18)
right.set_xlabel("早晚期增强并启用早期判决，减去仅晚期（百分点）",fontsize=9,labelpad=12)
for row in range(3):
    for col in range(3):
        d=delta[row,col]
        right.text(col,row,f"{d:+.2f}" if abs(d)>=.005 else "0.00",ha="center",va="center",fontsize=13,
                   color="white" if abs(d)>scale*.63 else "#192c3c")
for spine in right.spines.values():
    spine.set_visible(False)
fig.subplots_adjust(left=.14,right=.98,wspace=.29,bottom=.28,top=.86)
for suffix in ("png","svg"):
    fig.savefig(here/f"M2早晚期配对对比.{suffix}",dpi=200,bbox_inches="tight",pad_inches=.17)
plt.close(fig)
