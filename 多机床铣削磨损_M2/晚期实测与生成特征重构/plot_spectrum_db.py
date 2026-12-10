"""Compare the original FFT amplitudes on one physical dB reference; audit the 3–6 kHz band."""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

import plot_template as panel


def write_band_stats(freq, amp, physical_spans, freq_max):
    # Positive bins only. All bins in both bands share the same width and Hann correction.
    band = (freq > 0) & (freq <= freq_max)
    high = (freq >= 3000) & (freq <= freq_max)
    rows = []
    for series, label in enumerate(("实测", "GAN 特征重构")):
        for i, channel in enumerate(panel.CHANNELS):
            trace = amp[series, i]
            peak_index = np.flatnonzero(band)[np.argmax(trace[band])]
            peak = trace[peak_index]
            median = np.median(trace[high])
            rows.append([label, channel, freq[peak_index], peak, median,
                         np.quantile(trace[high], .95), trace[high].max(),
                         median/physical_spans[i], 100*median/peak,
                         20*np.log10(median/peak),
                         100*np.sum(trace[high]**2)/np.sum(trace[band]**2)])
    with (panel.OUT / "高频幅值核验.csv").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["曲线", "通道", "0–6 kHz正频率主峰_Hz", "主峰幅值_N",
                         "3–6 kHz幅值中位数_N", "3–6 kHz幅值95分位_N", "3–6 kHz最大幅值_N",
                         "线性模板归一化高频幅值中位数", "高频幅值中位数占主峰_%",
                         "高频幅值中位数相对本曲线主峰_dB", "3–6 kHz占0–6 kHz正频率谱能量_%"])
        for series, channel, *values in rows:
            writer.writerow([series, channel, *[f"{value:.10g}" for value in values]])


def draw(freq, amp, audit, *, save=panel.export):
    limit = audit["frequency_display_max_hz"]
    keep = (freq >= 0) & (freq <= limit)
    a = amp[..., keep]
    # A zero can occur in a general signal; it has no finite dB coordinate.
    db = np.full_like(a, np.nan)
    np.log10(a, where=a > 0, out=db)
    db *= 20
    lower = 20*np.floor(np.nanmin(db)/20)
    upper = 20*np.ceil(np.nanmax(db)/20)
    ticks = np.arange(np.ceil(lower/40)*40, upper+1, 40)
    with plt.rc_context({"font.family": "Arial", "mathtext.fontset": "custom",
                         "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "svg.fonttype": "none",
                         "svg.hashsalt": "m2-template-db-re-1N", "path.simplify": False,
                         "axes.unicode_minus": False}):
        fig, axes = panel.layout(False)
        for i, ax in enumerate(axes):
            for s, color in enumerate((panel.BLUE, panel.RED)):
                ax.plot(freq[keep], db[s, i], color=color, linewidth=panel.pt(.73),
                        solid_capstyle="butt", zorder=2+s*.1)
            ax.set(xlim=(0, limit), ylim=(lower, upper),
                   xticks=np.arange(0, limit+1, 1000), yticks=ticks)
        fig.text(.044, .52, "Amplitude (dB re 1 N)", ha="center", va="center",
                 rotation=90, fontsize=panel.pt(11.2), color=panel.INK)
        save(fig, "频谱对比_分贝", audit,
                     caption="晚期实测与 GAN 特征重构的单边幅值谱（dB re 1 N）",
                     scale_description="四行两色均用 20 log10(A / 1 N)，0 dB 对应 1 N。"
                                       "展示 0–6000 Hz 内全部 FFT 频点。")


if __name__ == "__main__":
    panel.OUT.mkdir(exist_ok=True)
    audit = json.loads((panel.ROOT / "样本溯源与重构核验.json").read_text(encoding="utf8"))
    with np.load(panel.ROOT / "同一对样本与作图数据.npz") as data:
        normalized, _, span = panel.pairs(data)
        f, scaled = panel.spectra(normalized, audit["nominal_fs_hz"])
        amp = scaled*span[None, :, None]
        np.testing.assert_array_equal(f, data["frequencies_hz"])
        np.testing.assert_allclose(amp[0, :3], data["measured_amplitude_N"], atol=1e-10)
        np.testing.assert_allclose(amp[1, :3], data["reconstructed_amplitude_N"], atol=1e-10)
    draw(f, amp, audit)
    write_band_stats(f, amp, span, audit["frequency_display_max_hz"])
