"""Render the measured comparisons from the offline result tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main():
    here = Path(__file__).resolve().parent
    overall = pd.read_csv(here/"总体效果.csv").set_index("方法")
    folds = pd.read_csv(here/"逐刀效果.csv").set_index(["方法","测试刀"])
    for name in ("Microsoft YaHei","SimHei","Noto Sans CJK SC"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"svg.fonttype":"none","font.size":11,"axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,(ax,bx) = plt.subplots(1,2,figsize=(12.5,5.8),gridspec_kw={"width_ratios":[1.15,1]})
    codes = ["A","B","C","D","E","time","wear","single","two","mono"]
    labels = ["A　整体统计","B　源刀 Tucker","C　旧版阶段平移","D　共享张量",
              "E　共享张量＋阶段约束","F　时间插值","F　磨损插值","G　单阶段 GAN","G　两阶段 GAN","H　两阶段＋单调约束"]
    y=np.arange(len(codes))
    colors = ["#244F83","#C05C20","#198374"]
    for j,(metric,offset,marker) in enumerate([("准确率",-.16,"o"),("Macro-F1",0,"s"),("晚期F1",.16,"D")]):
        ax.scatter(overall.loc[codes,metric],y+offset,s=47,marker=marker,color=colors[j],label=metric,zorder=3)
    ax.set_yticks(y,labels)
    ax.set_ylim(9.65,-.7)
    ax.set_xlim(81.5,98)
    ax.set_xticks([82,86,90,94,98])
    ax.set_xlabel("三把测试刀的平均得分（%）")
    ax.set_title("八轮实验的分类表现",loc="left",pad=15,fontweight="bold")
    ax.grid(axis="x",alpha=.22)
    ax.axhline(4.5,color="#9ca9b4",linestyle="--",lw=.8)
    ax.legend(loc="upper center",bbox_to_anchor=(.48,-.12),ncol=3,frameon=False,fontsize=10)
    bx.set_title("完整方案 H 相对无增强 E 的召回率变化",loc="left",pad=15,fontweight="bold")
    for j,(metric,label,color) in enumerate([("早期召回","早期召回","#9B554A"),("晚期召回","晚期召回","#198374")]):
        diffs=[folds.loc[("mono",h),metric]-folds.loc[("E",h),metric] for h in (4,5,6)]
        yp=np.arange(3)+(j-.5)*.24
        bx.barh(yp,diffs,height=.20,color=color,label=label,zorder=2)
        for yy,val in zip(yp,diffs):
            bx.text(val+(.6 if val>=0 else -.6),yy,f"{val:+.2f}" if abs(val)>.00001 else "0.00",
                    va="center",ha="left" if val>=0 else "right",fontsize=10,color=color)
    bx.set_yticks(range(3),["T4","T5","T6"])
    bx.set_ylim(2.52,-.48)
    bx.set_xlim(-40.5,12)
    bx.set_xticks([-40,-30,-20,-10,0,10])
    bx.set_xlabel("召回率变化（百分点）")
    bx.grid(axis="x",alpha=.22)
    bx.axvline(0,color="#657480",lw=1)
    bx.legend(loc="upper center",bbox_to_anchor=(.50,-.12),ncol=2,frameon=False,fontsize=10)
    fig.subplots_adjust(left=.18,right=.98,bottom=.20,top=.9,wspace=.24)
    for suffix in ("svg","png"):
        fig.savefig(here/("八轮效果对比."+suffix),dpi=155,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
