"""Render the two diagnostic figures from one frozen measured/reconstructed pair."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


OUT = Path(__file__).resolve().parent
BLUE = "#1754B1"
RED = "#D33338"
INK = "#203545"
MUTED = "#526574"


def draw(kind, data, audit):
    is_time = kind == "time"
    if is_time:
        limits = slice(audit["time_display_start"], audit["time_display_stop_exclusive"])
        xx = (data["time_s"][limits]-data["time_s"][limits][0])*1000
        real = data["measured_N"][:, limits]
        reconstructed = data["feature_reconstruction_N"][:, limits]
        title, name = "M2 晚期样本的时域波形对比", "时序信号对比"
        footer = "显示稳定切片中央 45 ms，保留三向切削力的原始量纲。红线为固定随机相位下的一种重构。"
        x_label, ticks = "时间（ms）", np.arange(0, 46, 5)
    else:
        cutoff = audit["frequency_display_max_hz"]
        limits = data["frequencies_hz"] <= cutoff
        xx = data["frequencies_hz"][limits]
        real = data["measured_amplitude_N"][:, limits]
        reconstructed = data["reconstructed_amplitude_N"][:, limits]
        title, name = "M2 晚期样本的单边幅值谱对比", "频谱对比"
        footer = "对同一对 4,096 点波形去均值、加 Hann 窗后计算单边幅值谱。采样率 25 kHz，频率间隔 6.10 Hz。"
        x_label, ticks = "频率（Hz）", np.arange(0, cutoff+1, 1000)

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9.2, 6.2))
    fig.subplots_adjust(left=.12, right=.971, top=.839, bottom=.152, hspace=.22)
    fig.text(.121, .951, title, fontsize=17, color=INK, fontweight="bold", va="center")
    details = (f"留出刀 T{audit['held_tool']} 实测切片，磨损标签 {audit['actual_wear_um']:.0f} μm"
               f"     |     源刀 T{audit['generated_donor']} 生成条件 {audit['conditioned_wear_um']:.1f} μm")
    fig.text(.121, .891, details, fontsize=10.2, color=MUTED, va="center")
    for k, (ax, channel) in enumerate(zip(axes, "xyz")):
        a, b = real[k], reconstructed[k]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1E7EB", linewidth=.65)
        if not is_time:
            ax.fill_between(xx, 0, a, color=BLUE, alpha=.10, linewidth=0)
            ax.fill_between(xx, 0, b, color=RED, alpha=.10, linewidth=0)
        ax.plot(xx, a, color=BLUE, alpha=.94, linewidth=1.03, label="实测信号", zorder=3)
        ax.plot(xx, b, color=RED, alpha=.89, linewidth=.92, label="GAN 特征重构", zorder=2)
        if is_time:
            low, high = min(a.min(), b.min()), max(a.max(), b.max())
            pad = (high-low)*.065
            ax.set_ylim(low-pad, high+pad)
        else:
            ax.set_ylim(0, max(a.max(), b.max())*1.085)
        ax.set_ylabel(f"$F_{channel}$（N）" if is_time else f"$|F_{channel}|$（N）",
                      fontsize=11.0, color=INK)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
        for spine in ax.spines.values():
            spine.set_color("#AFBDC8")
            spine.set_linewidth(.8)
        ax.tick_params(colors=INK, length=3, width=.7, labelsize=9.5)
    fig.align_ylabels(axes)
    axes[-1].set_xticks(ticks)
    axes[-1].set_xlim(ticks[0], ticks[-1])
    axes[-1].set_xlabel(x_label, fontsize=11, color=INK, labelpad=5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="center right", bbox_to_anchor=(.976, .948),
               frameon=False, handlelength=2.0, handletextpad=.5, columnspacing=1.0,
               borderaxespad=0, labelcolor=INK, fontsize=10.3)
    fig.text(.121, .040, footer, fontsize=9.25, color=MUTED)
    fig.savefig(OUT / (name+".svg"), facecolor="white")
    fig.savefig(OUT / (name+".png"), dpi=300, facecolor="white")
    plt.close(fig)


def write_notes(data, a):
    included = (data["frequencies_hz"] > 0) & (data["frequencies_hz"] <= a["frequency_display_max_hz"])
    f = data["frequencies_hz"][included]
    real = data["measured_amplitude_N"][:, included]
    red = data["reconstructed_amplitude_N"][:, included]
    rows = []
    for i, axis in enumerate("XYZ"):
        r, g = real[i].argmax(), red[i].argmax()
        rows.append(f"| {axis} | {f[r]:.2f} | {real[i, r]:.2f} | {f[g]:.2f} | {red[i, g]:.2f} |")
    lines = [
        "# M2 晚期实测波形与生成特征重构",
        "",
        f"蓝线为 T{a['held_tool']} 实测文件 {a['reference_file']} 的原稳定切片。"
        f"按加工顺序取晚期样本的中间一条，为第 {a['late_reference_rank']} 条，磨损标签为 {a['actual_wear_um']:.0f} μm。"
        f"红线使用完整两阶段 GAN（含单调性损失、种子 {a['gan_seed']}）归档的第 {a['generated_index_zero_based']+1} 个生成特征对。"
        f"在供体标准化工况距离不超过 1.5 的样本中，按与实测磨损量的绝对差最小选择。供体为 T{a['generated_donor']}，"
        f"拟合磨损条件为 {a['conditioned_wear_um']:.3f} μm，标准化工况距离为 {a['condition_distance']:.3f}。"
        "本次图例按阶段、加工序号、工况与磨损标签选取。T5 的匿名信号按原实验协议参与共享基拟合，生成器仅用源刀晚期数据训练。",
        "",
        "## 红线的含义",
        "",
        "GAN 在冻结的共享 Tucker 坐标中产生 3 个整段均值和 30 个局部波动核心系数。"
        "为把它们展示在时域中，先逆标准化，用供体侧的三个正交投影基转回近似的多窗描述。"
        "以整窗的截断实倒谱初始化谱包络，以对数均方根初始化幅度，用独立且固定的随机相位合成初始波形。"
        "随后只调整频率方向平滑的幅值增益，使原有七个局部窗和整窗重新编码后的核心接近目标核心，最后加回生成均值。"
        "完整切片的傅里叶相位保持初始化取值。实测对照的逐点信号在重构完成后单独读取，供体端点的原始波形也未用于重构。"
        "该操作仅用于本次可视化。逐点相位和窄带谱峰不由这 33 个数唯一确定，示例曲线仅代表一种相容解。",
        "",
        f"原 NumPy 特征代码独立回算的标准化核心均方根误差为 {a['final_core_rmse_standardized']:.6g}，"
        f"最大绝对误差为 {a['final_core_max_abs_standardized']:.6g}。该误差衡量对生成特征的复现程度。它不衡量与蓝线的逐点吻合程度。",
        "",
        "## 横轴、幅度与样本来源",
        "",
        f"两图使用同一对 {a['n']:,} 点的三向切削力切片，标称采样率 {a['nominal_fs_hz']:,} Hz。"
        f"由实测文件时间戳复核为 {a['measured_fs_hz']:.4f} Hz。时域展示中央 45 ms。"
        "频谱使用全部采样点，去整段均值，加对称 Hann 窗，按窗系数和校正幅值，正频率除奈奎斯特频点外加倍。"
        f"图中显示 0–6,000 Hz，频率间隔为 {a['frequency_spacing_hz']:.6f} Hz。两条曲线使用相同的牛顿量纲和纵轴尺度。",
        "",
        "| 通道 | 实测主峰（Hz） | 实测幅值（N） | 重构主峰（Hz） | 重构幅值（N） |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
        f"生成端点为 {a['left_source_file']} 和 {a['right_source_file']}。"
        "真实文件及原实验归档的 SHA-256、切片位置与生成索引见《样本溯源与重构核验.json》。"
        "复现时依次运行 reconstruct.py 和 plot_signals.py。在同目录的 NPZ 中可以读取原始绘图数组、归档生成向量及回算向量。",
        "",
    ]
    (OUT / "作图说明.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans", "sans-serif"],
                         "svg.fonttype": "none", "svg.hashsalt": "M2-late-wave-pair",
                         "figure.facecolor": "white", "axes.unicode_minus": False})
    audit = json.loads((OUT / "样本溯源与重构核验.json").read_text(encoding="utf8"))
    with np.load(OUT / "同一对样本与作图数据.npz") as data:
        for kind in ("spectrum", "time"):
            draw(kind, data, audit)
        write_notes(data, audit)
