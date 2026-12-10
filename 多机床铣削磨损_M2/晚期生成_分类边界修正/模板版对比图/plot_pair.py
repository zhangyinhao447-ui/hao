"""Plot the archived T5 pair using the original template's time window and scales."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent / "results"
TEMPLATE = OUT.parent.parent / "晚期实测与生成特征重构"
sys.path.insert(0, str(TEMPLATE))
import plot_template as panel
from plot_spectrum_db import draw as draw_db
from matplotlib.lines import Line2D


def checked_archive(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Archive digest mismatch: {path}")


def save(fig, name, audit, *, caption=None, scale_description=None):
    is_time = name == "时序信号对比"
    labels = ["Measured (T5)", "GAN feature reconstruction (T4)"]
    handles = [Line2D([], [], color=c, linewidth=panel.pt(2.5)) for c in (panel.BLUE, panel.RED)]
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.516, .96), frameon=False,
               fontsize=panel.pt(11.5), handlelength=1.6, handletextpad=.5, columnspacing=1.8,
               ncol=2, labelcolor=panel.INK, borderpad=0)
    for ax, label in zip(fig.axes, [r"$F_x$", r"$F_y$", r"$F_z$", r"$\|F\|$"]):
        pos = ax.get_position()
        fig.text(.957, pos.y0 + pos.height/2, label, ha="center", va="center",
                 color=panel.INK, fontsize=panel.pt(13))
    if caption is None:
        caption = panel.T_CAPTION if is_time else panel.F_CAPTION
    scale = scale_description or "每个通道沿用旧版对比图的归一化上下限，两条曲线使用同一尺度。"
    desc = (f"{caption}。各行依次为 X、Y、Z 向力与合力。蓝色为 T5 晚期实测切片 {audit['reference_file']}"
            f"（{audit['actual_wear_um']:.0f} μm），红色为 T4 条件（{audit['conditioned_wear_um']:.1f} μm）下"
            f"生成的成对特征经分类边界保护后的波形重构。GAN 种子 {audit['gan_seed']}，相位种子 "
            f"{audit['phase_seed']}。{scale}")
    kwargs = dict(facecolor=(1, 1, 1, 0), transparent=False, edgecolor="none")
    fig.savefig(OUT / f"{name}.svg", metadata={"Title": caption, "Description": desc, "Date": None}, **kwargs)
    fig.savefig(OUT / f"{name}.png", dpi=panel.EXPORT_DPI,
                metadata={"Title": caption, "Description": desc}, **kwargs)
    panel.plt.close(fig)


def main():
    manifest = json.loads((RESULTS / "T5同一531Hz样本.json").read_text(encoding="utf-8"))
    sample = RESULTS / "T5同一531Hz样本.npz"
    checked_archive(sample, manifest["sha256"])
    checked_archive(RESULTS / f"boundary_T{manifest['tool']}_s{manifest['gan_seed']}.npz", manifest["features_sha256"])
    original = json.loads((TEMPLATE / "样本溯源与重构核验.json").read_text(encoding="utf-8"))
    assert (manifest["tool"], manifest["donor"], manifest["file"], manifest["plan"]) == (
        original["held_tool"], original["generated_donor"], original["reference_file"], original["generated_index_zero_based"])
    audit = {k: original[k] for k in ("nominal_fs_hz", "frequency_display_max_hz", "reference_file",
                                      "actual_wear_um", "conditioned_wear_um")}
    audit.update(manifest)
    with np.load(sample) as new, np.load(TEMPLATE / "同一对样本与作图数据.npz") as old:
        np.testing.assert_array_equal(new["measured"], old["measured_N"])
        raw = np.stack([new["measured"], new["protected"]])
        assert raw.shape == (2, 3, 4096) and np.isfinite(raw).all()
        old_normalized, lower, span = panel.pairs(old)
        time = old["time_s"]
        expected_freq = old["frequencies_hz"]
    # The resultant is formed in newtons before applying the historical channel scales.
    physical = np.concatenate([raw, np.linalg.norm(raw, axis=1, keepdims=True)], axis=1)
    normalized = (physical - lower[None, :, None]) / span[None, :, None]
    np.testing.assert_allclose(normalized[0], old_normalized[0], atol=1e-12)
    assert normalized.min() >= -1e-12 and normalized.max() <= 1 + 1e-12
    freq, amp = panel.spectra(normalized, audit["nominal_fs_hz"])
    np.testing.assert_array_equal(freq, expected_freq)
    amp_n = amp * span[None, :, None]
    win = np.hanning(raw.shape[-1])
    fft = np.abs(np.fft.rfft((physical - physical.mean(axis=-1, keepdims=True)) * win)) / win.sum()
    fft[..., 1:-1] *= 2
    np.testing.assert_allclose(amp_n, fft, atol=1e-10)
    band = (freq > 0) & (freq <= audit["frequency_display_max_hz"])
    peak_bins = np.flatnonzero(band)[np.argmax(amp_n[..., band], axis=-1)]
    with (RESULTS / "wave_T5.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = {r["axis"]: r for r in csv.DictReader(src) if r["file"] == manifest["file"] and r["arm"] == "protected"}
    for channel, label in enumerate("XYZ"):
        row = rows[label]
        bins = peak_bins[:, channel]
        np.testing.assert_allclose(freq[bins], [float(row["true_peak_Hz"]), float(row["own_peak_Hz"])])
        np.testing.assert_allclose(amp_n[[0, 1], channel, bins], [float(row["true_peak_N"]), float(row["own_peak_N"])])

    panel.plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "m2-protected-t5",
                               "axes.unicode_minus": False, "path.simplify": False, "savefig.bbox": None})
    panel.spectrum_plot(freq, amp, audit, save=save, overlay_widths=(3., 1.35))
    start, end, seconds = panel.time_plot(normalized, time, audit, save=save)
    draw_db(freq, amp_n, audit, save=save)
    print(f"Time samples [{start}, {end}), {seconds*1000:.2f} ms, spectrum {int(band.sum())+1} bins including DC.")
    for i, label in enumerate(("Fx", "Fy", "Fz", "resultant")):
        bins = peak_bins[:, i]
        print(label, "peak Hz", freq[bins], "amplitude N", amp_n[[0, 1], i, bins])


if __name__ == "__main__":
    main()
