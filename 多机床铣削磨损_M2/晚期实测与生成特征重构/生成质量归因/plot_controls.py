"""Plot two controlled comparisons from audit.py in physical units."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,"axes.unicode_minus":False,
                     "svg.fonttype":"none","savefig.facecolor":"white"})
FS = 25000
COLORS = ("#17488D","#C94736")


def amplitude(x):
    w = np.hanning(len(x))
    a = abs(np.fft.rfft((x-x.mean())*w))/w.sum()
    a[1:-1] *= 2
    return a


def main():
    with np.load(OUT/"原图受控对照波形.npz") as stored:
        waves={key:stored[key][1] for key in stored}
    panels=[
        (("T5_measured","T5_self"), ("T5 实测","T5 自身特征重构"), "A　固定同一段 T5 实测特征"),
        (("two_mono","two_mono_with_T4_magnitude"), ("原重构","换用 T4 实测幅度谱初始化"), "B　固定同一个 GAN 生成特征"),
    ]
    n=len(waves["T5_measured"])
    f=np.fft.rfftfreq(n,1/FS)
    keep=(f>0)&(f<=1500)
    middle=np.arange(n//2-250,n//2+251)
    t=(middle-middle[0])*1000/FS
    fig,axes=plt.subplots(2,2,figsize=(10,6.3))
    fig.subplots_adjust(left=.083,right=.983,bottom=.105,top=.87,hspace=.87,wspace=.23)
    for row,(keys,labels,title) in enumerate(panels):
        time,spec=axes[row]
        lines=[]
        for key,lab,color in zip(keys,labels,COLORS):
            signal=waves[key]
            line,=time.plot(t,(signal-signal.mean())[middle],color=color,linewidth=1.05,label=lab)
            lines.append(line)
            a=amplitude(signal)
            spec.plot(f[keep],a[keep],color=color,linewidth=1.3)
        spec.axvline(f[87],color="#747B83",ls=":",lw=.85,zorder=0)
        spec.text(f[87]+28,308,"531 Hz",color="#4E5660",fontsize=9)
        time.set(xlim=(0,20),ylim=(-1150,1150),xticks=[0,5,10,15,20],yticks=[-1000,-500,0,500,1000],
                 xlabel="时间（ms）",ylabel="去均值 Y 向力（N）")
        spec.set(xlim=(0,1500),ylim=(0,400),xticks=[0,300,600,900,1200,1500],
                 xlabel="频率（Hz）",ylabel="单边幅值（N）")
        for ax in (time,spec):
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["bottom","left"]].set_color("#89939C")
            ax.grid(axis="y",color="#E1E5E9",linewidth=.55)
            ax.tick_params(length=3,color="#89939C")
        y=time.get_position().y1+.035
        fig.text(.083,y,title,weight="bold",fontsize=12,ha="left",va="center")
        fig.legend(lines,labels,loc="center right",bbox_to_anchor=(.985,y),frameon=False,ncol=2,
                   handlelength=2.4,columnspacing=1.8)
    fig.savefig(OUT/"波形差异归因对照.png",dpi=200)
    fig.savefig(OUT/"波形差异归因对照.svg")
    plt.close(fig)


if __name__=="__main__":
    main()
