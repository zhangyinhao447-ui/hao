"""Show the measured prediction flips on the actual late-minus-middle score scale."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from boundary import HERE


def main():
    d=pd.read_csv(HERE/"原12次翻转的分数分解.csv")
    d["run"]=d.file.str.extract(r"R(\d+)C",expand=False).astype(int)
    d["introduced"]=d.old==d.truth
    d=d.sort_values(["introduced","held","run","seed"],ascending=[False,True,True,True])
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"svg.fonttype":"none","font.size":10})
    fig,ax=plt.subplots(figsize=(9.0,5.6))
    positions=np.arange(len(d))[::-1]
    labels=[]
    for y,row in zip(positions,d.itertuples()):
        color="#AB4138" if row.introduced else "#247551"
        ax.plot([row.old_late_minus_mid,row.new_late_minus_mid],[y,y],color=color,lw=1.6,zorder=2)
        ax.scatter(row.old_late_minus_mid,y,facecolor="white",edgecolor="#384756",s=43,zorder=3)
        ax.scatter(row.new_late_minus_mid,y,c=color,s=23,zorder=4)
        labels.append(f"T{row.held}  R{row.run}   ·   {row.seed}")
    ax.axvline(0,color="#5C6974",lw=1.05,ls="--",zorder=1)
    ax.axhline(3.5,color="#C5CDD1",lw=.8)
    ax.set(yticks=positions,yticklabels=labels,xlim=(-.092,.096),ylim=(-.65,11.65),
           xlabel="晚期得分减中期得分（负值倾向中期，正值倾向晚期）")
    ax.grid(axis="x",color="#E3E7EA",linewidth=.65)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9DA8B1")
    ax.tick_params(axis="y",length=0,pad=8)
    fig.subplots_adjust(left=.225,right=.975,top=.86,bottom=.135)
    fig.text(.05,.95,"原两阶段与上一版之间的 12 次中晚期判决翻转",weight="bold",fontsize=14)
    fig.text(.05,.895,"刀具 / 文件加工序号 / GAN 种子",fontsize=9,color="#4F5B63")
    markers=[Line2D([],[],color="none",marker="o",markerfacecolor="white",markeredgecolor="#384756",label="原两阶段得分"),
             Line2D([],[],color="none",marker="o",markerfacecolor="#AB4138",markeredgecolor="#AB4138",label="上一版新增误判"),
             Line2D([],[],color="none",marker="o",markerfacecolor="#247551",markeredgecolor="#247551",label="上一版纠正误判")]
    fig.legend(handles=markers,loc="upper right",bbox_to_anchor=(.982,.94),ncol=3,frameon=False,
               handletextpad=.35,columnspacing=1)
    for ext in ("png","svg"):
        fig.savefig(HERE/f"十二次中晚期翻转.{ext}",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    main()
