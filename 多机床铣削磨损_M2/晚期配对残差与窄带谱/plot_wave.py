"""Visualize the original figure's exact T5 example under both synthesis protocols."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import HERE, OUT, audit, rec


def main():
    z=audit.data(OUT/"T5原图同位置新旧波形.npz")
    ref=z["measured"]
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "svg.fonttype":"none","font.size":10})
    fig,axes=plt.subplots(2,2,figsize=(10,6.0))
    fig.subplots_adjust(left=.09,right=.985,bottom=.1,top=.88,hspace=.88,wspace=.24)
    mid=np.arange(rec.N//2-250,rec.N//2+251)
    ms=(mid-mid[0])/rec.FS*1000
    f=audit.FREQ
    show=(f>0)&(f<=1500)
    all_waves=[ref,z["old_smooth"],z["new_spectral"]]
    ylim=max(np.max(abs((w[1]-w[1].mean())[mid])) for w in all_waves)
    ymax=max(rec.amplitude_spectrum(w)[1,show].max() for w in all_waves)
    for row,(arm,title) in enumerate((("old_smooth","A　原两阶段 GAN 特征与倒谱重构"),
                                      ("new_spectral","B　新版两阶段 GAN 特征与窄带谱重构"))):
        time,spec=axes[row]
        for sig,color,label in ((ref,"#154887","T5 实测"),(z[arm],"#C63D32","源刀生成特征重构")):
            time.plot(ms,(sig[1]-sig[1].mean())[mid],lw=1.05,color=color,label=label)
            spec.plot(f[show],rec.amplitude_spectrum(sig)[1,show],lw=1.15,color=color)
        time.set(xlabel="时间（ms）",ylabel="去均值 Y 向力（N）",xlim=(0,20),ylim=(-1.1*ylim,1.1*ylim))
        spec.set(xlabel="频率（Hz）",ylabel="单边幅值（N）",xlim=(0,1500),ylim=(0,1.12*ymax))
        pos=time.get_position().y1+.034
        fig.text(.09,pos,title,weight="bold",fontsize=12,va="center")
        handles,labels=time.get_legend_handles_labels()
        fig.legend(handles,labels,loc="center right",bbox_to_anchor=(.985,pos),ncol=2,frameon=False)
        for ax in (time,spec):
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",color="#E1E5EA",linewidth=.55)
            ax.spines[["bottom","left"]].set_color("#89939C")
    for ext in ("png","svg"):
        fig.savefig(HERE/f"T5同一晚期文件_新版对照.{ext}",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
