"""Show the measured SVM evidence and donor votes for each of T5's 39 true early files."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

here=Path(__file__).resolve().parent
d=pd.read_csv(here/"T5全部39个早期逐文件.csv").sort_values("run")
f=pd.read_csv(here/"全部逐文件预测.csv.gz")
f=f[(f.held==5)&(f.seed==42)&(f.truth==0)].set_index("file").loc[d.file]
x=d.run.to_numpy()
mpl.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"svg.fonttype":"none","font.size":10})
fig,axes=plt.subplots(3,1,sharex=True,figsize=(10,6.1),gridspec_kw={"height_ratios":[2.5,1.55,.7]})
ax,kn,states=axes
ax.axhspan(-.25,.25,facecolor="#f1f3f5",zorder=-2)
ax.axhline(0,color="#606c77",lw=.9)
for col,label,color,lw in (("global_gap","整体统计","#21659a",1.5),("core_gap","Tucker 核心","#b25b16",1.4),
                            ("fused_gap","原融合得分","#26333b",2.1)):
    ax.plot(x,d[col],lw=lw,label=label,color=color)
ax.set_title("T5 的 39 个实测早期文件",loc="left",fontweight="bold",pad=16)
ax.set_ylabel("早期得分 − 中期得分")
ax.legend(loc="upper right",ncol=3,frameon=False)
ax.text(39.5,.24,"校正区间",ha="right",va="top",color="#566572",fontsize=8)
for col,label,color,mark,dx in (("global_early_among_15_T4","源刀 T4","#3868a0","o",-.12),
                               ("global_early_among_15_T6","源刀 T6","#368871","D",.12)):
    kn.plot(x+dx,d[col],marker=mark,color=color,label=label,ms=3.3,lw=1.)
kn.axhline(15,ls="--",color="#687781",lw=.8,zorder=-1)
kn.set(ylim=(-1,17.0),yticks=[0,5,10,15],ylabel="15 个近邻中的早期数")
kn.legend(loc="lower left",ncol=2,frameon=False)
for panel in (ax,kn):
    panel.spines[["top","right"]].set_visible(False)
    panel.tick_params(length=2)
states.imshow(np.vstack((f.old_mono,f.pred_mono)),aspect="auto",interpolation="nearest",origin="upper",
              extent=(.5,39.5,1.5,-.5),cmap=ListedColormap(["#5293ad","#d99251"]),vmin=0,vmax=1)
states.set(yticks=[0,1],yticklabels=["原判决","修正后"],xlabel="加工序号（仅用于离线定位）",xlim=(.5,39.5),
           xticks=[1,5,10,15,20,25,30,35,39])
states.spines[:].set_visible(False)
states.tick_params(length=0,pad=5)
states.legend(handles=[Patch(facecolor="#5293ad",label="判为早期"),Patch(facecolor="#d99251",label="判为中期")],
              loc="upper center",bbox_to_anchor=(.5,-.95),frameon=False,ncol=2)
fig.subplots_adjust(left=.13,right=.98,bottom=.22,top=.91,hspace=.25)
for suffix in ("svg","png"):
    fig.savefig(here/f"T5逐文件误判诊断.{suffix}",bbox_inches="tight",pad_inches=.18,dpi=190)
plt.close(fig)
