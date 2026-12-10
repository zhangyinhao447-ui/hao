"""Render the same archived waveform pair in the two supplied four-panel layouts."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.signal import periodogram


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "模板版"
REFERENCE_DPI = 150
EXPORT_DPI = 600
BLUE, RED, INK = "#0000ff", "#ff0000", "#262626"
T_CAPTION = "实测与 GAN 特征重构的归一化切削力时域波形"
F_CAPTION = "实测与 GAN 特征重构的归一化切削力幅值谱"
CHANNELS = ("X 向力", "Y 向力", "Z 向力", "合力")


def pt(pixels):
    """Convert reference-image pixels to physical points."""
    return pixels * 72 / REFERENCE_DPI


def pairs(data):
    raw = np.stack([data["measured_N"], data["feature_reconstruction_N"]])
    resultant = np.linalg.norm(raw, axis=1, keepdims=True)
    wave = np.concatenate((raw, resultant), axis=1)
    lower = wave.min(axis=(0, 2))
    span = np.ptp(wave, axis=(0, 2))
    assert (span > 0).all()
    normalized = (wave-lower[None, :, None]) / span[None, :, None]
    return normalized, lower, span


def spectra(wave, fs):
    n = wave.shape[-1]
    freq, power = periodogram(wave, fs=fs, window=np.hanning(n), scaling="spectrum",
                              detrend="constant", axis=-1)
    # For an even-length signal the one-sided amplitude equals sqrt(2 P) in the interior.
    power[..., 1:-1] *= 2
    return freq, np.sqrt(power)


def layout(is_time):
    # Axes boundaries in original template pixels, measured from the upper left.
    if is_time:
        w, h = 560, 422
        left, right = 72.6, 506.8
        rows = [(31.8, 90.9), (124.3, 182.1), (216.7, 274.8), (309.9, 367.6)]
    else:
        w, h = 530, 402
        left, right = 68.9, 479.5
        rows = [(30.0, 93.8), (118.1, 181.5), (205.9, 269.8), (294.8, 357.5)]
    fig = plt.figure(figsize=(w/REFERENCE_DPI, h/REFERENCE_DPI), dpi=REFERENCE_DPI,
                     facecolor=(1, 1, 1, 0))
    axes = []
    for top, bottom in rows:
        ax = fig.add_axes([left/w, 1-bottom/h, (right-left)/w, (bottom-top)/h],
                          facecolor="white")
        for side, spine in ax.spines.items():
            spine.set_visible(is_time or side in ("bottom", "left"))
            spine.set_color(INK)
            spine.set_linewidth(pt(.9 if is_time else .8))
        ax.tick_params(direction="in", top=is_time, right=is_time, labeltop=False,
                       labelright=False, colors=INK, width=pt(.9 if is_time else .8),
                       length=pt(4.4 if is_time else 3.0),
                       labelsize=pt(16 if is_time else 10.1))
        ax.tick_params(axis="x", pad=pt(9.6 if is_time else 5.5))
        ax.tick_params(axis="y", pad=pt(4.9 if is_time else 2.6))
        ax.grid(False)
        plain_number = FuncFormatter(lambda value, position: f"{value:g}")
        ax.xaxis.set_major_formatter(plain_number)
        ax.yaxis.set_major_formatter(plain_number)
        axes.append(ax)
    label = r"Time $\mathit{t}$/s" if is_time else r"Frequency $\mathit{f}$/Hz"
    fig.text((left+right)/(2*w), 1-(405.3 if is_time else 385.2)/h, label,
             ha="center", va="center", fontsize=pt(18.0 if is_time else 14.85),
             fontweight="bold", color=INK)
    return fig, axes


def export(fig, name, audit, *, caption=None, scale_description="每个通道的两条信号共用归一化尺度。"):
    if caption is None:
        caption = T_CAPTION if name == "时序信号对比" else F_CAPTION
    desc = (f"{caption}。从上到下为 X、Y、Z 和合力。蓝色为 T5 实测，红色为 T4 供体的 "
            f"GAN 特征在固定随机相位下的重构。实测标签 {audit['actual_wear_um']:.0f} μm，"
            f"生成条件 {audit['conditioned_wear_um']:.1f} μm。{scale_description}")
    kwargs = dict(facecolor=(1, 1, 1, 0), transparent=False, edgecolor="none")
    fig.savefig(OUT / (name+".svg"), metadata={"Title": caption, "Description": desc, "Date": None}, **kwargs)
    fig.savefig(OUT / (name+".png"), dpi=EXPORT_DPI,
                metadata={"Title": caption, "Description": desc}, **kwargs)
    plt.close(fig)


def time_plot(normalized, time, audit, *, save=export):
    # The reference traces end a little before the right boundary of the 0–0.045 s axis.
    count = int(np.floor(.0425*audit["nominal_fs_hz"])) + 1
    start = (len(time)-count)//2
    selected = slice(start, start+count)
    t = time[selected] - time[start]
    with plt.rc_context({"font.family": "Times New Roman", "font.weight": "bold", "mathtext.fontset": "custom",
                         "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
                         "mathtext.bf": "Times New Roman:bold"}):
        fig, axes = layout(True)
        for row, ax in enumerate(axes):
            for series, color in enumerate((BLUE, RED)):
                ax.plot(t, normalized[series, row, selected], color=color, linewidth=pt(3.45),
                        solid_capstyle="butt", solid_joinstyle="round", zorder=2+series*.1)
            ax.set_xlim(0, .045)
            ax.set_xticks(np.arange(10)*.005)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, .5, 1] if row < 3 else [0, .5])
        save(fig, "时序信号对比", audit)
    return start, start+count, float(t[-1])


def spectrum_plot(freq, amp, audit, *, save=export, overlay_widths=(3.0, 3.0)):
    limit = audit["frequency_display_max_hz"]
    keep = freq <= limit
    with plt.rc_context({"font.family": "Arial", "mathtext.fontset": "custom",
                         "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold"}):
        fig, axes = layout(False)
        for row, ax in enumerate(axes):
            for series, color in enumerate((BLUE, RED)):
                # A dense vertical stroke for every original FFT bin, blue behind red.
                stems = ax.vlines(freq[keep], 0, amp[series, row, keep], color=color,
                                  linewidth=pt(overlay_widths[series]), zorder=2+series*.1)
                stems.set_capstyle("butt")
            ax.set_xlim(0, limit)
            ax.set_xticks(np.arange(0, limit+1, 1000))
            top_step = .1 if row == 0 else .05
            upper = np.ceil(amp[:, row, :][:, keep].max()*1.025/top_step)*top_step
            ax.set_ylim(0, upper)
            ax.set_yticks([0, upper/2, upper] if row == 0 else [0, upper])
        save(fig, "频谱对比", audit)


def notes(audit, lower, span, start, stop, duration):
    rows = [f"| {label} | {lo:.4f} | {lo+r:.4f} |" for label, lo, r in zip(CHANNELS, lower, span)]
    content = [
        "# 模板版图注",
        "",
        "**频谱图**　M2 晚期实测信号与 GAN 生成特征重构信号的归一化单边幅值谱。",
        "",
        "**时序图**　同一对样本的归一化时域波形。",
        "",
        f"两图从上到下依次为 X 向力、Y 向力、Z 向力和三向合力。蓝色为留出刀 T5 的实测切片 "
        f"{audit['reference_file']}（磨损标签 {audit['actual_wear_um']:.0f} μm）。红色为源刀 T4 的 "
        f"GAN 生成特征在固定随机相位下的一种重构（生成条件 {audit['conditioned_wear_um']:.1f} μm）。"
        "合力先按每个时刻的三维力向量求欧氏范数，再对该时序作图和计算幅值谱。",
        "",
        "每一行共用一个尺度。基于该通道实测与重构两条完整切片的联合最小值 L 和最大值 H，"
        "将每个采样点换算为 (F−L)/(H−L)。两条曲线之间的幅度差和基线差由此保留。频谱沿用相同尺度，幅值无量纲。",
        "",
        "| 通道 | L（N） | H（N） |", "|---|---:|---:|", *rows,
        "",
        f"频谱使用全部 {audit['n']:,} 点，去均值、加对称 Hann 窗，并按窗系数和校正单边幅值。"
        f"采样率 {audit['nominal_fs_hz']/1000:g} kHz，频率间隔 {audit['frequency_spacing_hz']:.5f} Hz。"
        "展示 0–6,000 Hz 内的全部原始频点，各频点从零线起绘。",
        "",
        f"时域展示同一切片的中央 {duration*1000:.2f} ms（从零计数，切片内索引 {start} 至 {stop-1}）。"
        "横轴范围为 0–0.045 s。两张图使用原始归档中的同一对波形，分类与生成实验的结果沿用原归档。",
        "",
    ]
    (OUT / "图注与数据说明.md").write_text("\n".join(content), encoding="utf8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "m2-reference-style-v1",
                         "axes.unicode_minus": False, "path.simplify": False,
                         "savefig.bbox": None, "axes.grid": False})
    audit = json.loads((ROOT / "样本溯源与重构核验.json").read_text(encoding="utf8"))
    with np.load(ROOT / "同一对样本与作图数据.npz") as data:
        normalized, lower, span = pairs(data)
        f, amp = spectra(normalized, audit["nominal_fs_hz"])
        previous = np.stack([data["measured_amplitude_N"], data["reconstructed_amplitude_N"]])
        np.testing.assert_allclose(amp[:, :3]*span[None, :3, None], previous, atol=1e-10, rtol=1e-9)
        np.testing.assert_array_equal(f, data["frequencies_hz"])
        spectrum_plot(f, amp, audit)
        start, stop, duration = time_plot(normalized, data["time_s"], audit)
        notes(audit, lower, span, start, stop, duration)
