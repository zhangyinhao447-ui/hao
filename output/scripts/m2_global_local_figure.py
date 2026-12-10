"""Plot the overall and short-window statistics of the measured M2 force slices."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lxml import etree

from m2_embedding_data import FIGURES, REAL, ROOT
from m2_research_plots import GRID, INK, MUTED, STAGE_COLORS, STAGE_DARK, stage_keys, style

sys.path.insert(0, str(ROOT / "多机床铣削磨损_M1"))
import prepare_m1_slices as slices


FLUCT = ROOT / "多机床铣削磨损_小样本复现" / "M2"
NAME = "05_M2实测信号_整体统计与局部波动"
TOOLS = (4, 5, 6)
ZERO_COLOR = "#91A3B0"


def check_archive(path, manifest):
    expected = json.loads(manifest.read_text(encoding="utf-8"))["outputs"][path.name]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path


def read_measurements():
    labels_path = REAL / "per_tool_wear_stage_labels.csv"
    means_path = REAL / "force_means.npy"
    tensor_path = FLUCT / "fluctuation.npy"
    for path in (labels_path, means_path):
        check_archive(path, REAL / "prepared.json")
    check_archive(tensor_path, FLUCT / "features.json")
    meta = pd.read_csv(labels_path).sort_values("signal_row")
    np.testing.assert_array_equal(meta.signal_row, np.arange(len(meta)))
    counts = meta.groupby(["tool", "stage_code"]).size().unstack()
    np.testing.assert_array_equal(counts, [[39, 676, 213], [39, 713, 176], [36, 696, 196]])

    means = np.load(means_path).astype(float)
    tensor = np.load(tensor_path, mmap_mode="r")
    assert means.shape == (2784, 3) and tensor.shape == (2784, 3, 66, 8)
    # Tensor row 0 stores log RMS after subtracting the whole-slice mean.
    # Row 65 stores the signed window mean relative to the whole-slice mean.
    window_rms = np.exp(tensor[:, :, 0, :7].astype(float))
    offsets = tensor[:, :, 65, :7]
    assert np.isfinite(window_rms).all() and np.isfinite(offsets).all()

    # Check the middle run of every tool/stage directly against its HDF5 signal.
    examples = {}
    for cell, rows in meta.groupby(["tool", "stage_code"]):
        ordered = rows.sort_values("run")
        record = ordered.iloc[(len(ordered) - 1) // 2]
        row = int(record.signal_row)
        raw = (slices.DATA / record.file).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record.sha256
        cut = slice(int(record.start_sample), int(record.stop_sample_exclusive))
        force = np.stack([slices.published_vector(raw, k)[cut] for k in slices.FIELD_NAMES[1:4]])
        force = force.astype(np.float32).astype(float)
        assert force.shape == (3, slices.LENGTH)
        mu = force.mean(axis=1)
        dev = force - mu[:, None]
        windows = np.lib.stride_tricks.sliding_window_view(dev, slices.N_SHORT, axis=1)[:, ::slices.STEP]
        np.testing.assert_allclose(means[row], mu, rtol=1e-7, atol=1e-5)
        np.testing.assert_allclose(window_rms[row], np.sqrt((windows**2).mean(axis=-1)), rtol=4e-7)
        np.testing.assert_allclose(offsets[row], windows.mean(axis=-1), atol=1e-6)
        examples[cell] = record
    example = examples[(5, 1)]
    return meta, means, window_rms.mean(axis=2), example, offsets[int(example.signal_row)]


def draw_grouped(ax, meta, values):
    centers = np.arange(len(TOOLS))
    for stage, (color, label_color) in enumerate(zip(STAGE_COLORS, STAGE_DARK)):
        x = centers + (stage - 1) * 0.267
        groups = [values[meta.tool.eq(tool) & meta.stage_code.eq(stage)] for tool in TOOLS]
        heights = np.array([g.mean() for g in groups])
        spread = np.array([g.std(ddof=1) for g in groups])
        ax.bar(x, heights, width=0.215, color=color, linewidth=0, zorder=2)
        ax.errorbar(x, heights, yerr=spread, fmt="none", ecolor=INK,
                    elinewidth=0.8, capsize=2.4, capthick=0.8, zorder=3)
        for pos, height, sd in zip(x, heights, spread):
            direction = 1 if height >= 0 else -1
            ax.annotate(f"{height:.1f}".replace("-", "−"), (pos, height + direction * sd),
                        ((stage - 1) * 1.4, direction * 2.6), textcoords="offset points", ha="center",
                        va="bottom" if direction == 1 else "top", color=label_color,
                        fontsize=8.2, zorder=4)
    ax.set_xlim(-0.53, 2.53)
    ax.set_xticks(centers, [f"T{n}" for n in TOOLS])


def draw_windows(ax, values):
    positions = np.arange(1, 8)
    ax.bar(positions, values, width=0.59, color=STAGE_COLORS[1], linewidth=0, zorder=2)
    for pos, v in zip(positions, values):
        rounded = round(float(v), 1)
        label = f"{rounded:+.1f}".replace("-", "−") if rounded else "0.0"
        above = v >= 0
        ax.annotate(label, (pos, v), (0, 2.8 if above else -2.8), textcoords="offset points",
                    ha="center", va="bottom" if above else "top", color=STAGE_DARK[1],
                    fontsize=8.4, zorder=4)
    ax.set_xlim(0.42, 7.58)
    ax.set_xticks(positions)


def editable_svg(source):
    """Remove plotting-library wrappers while preserving text, clipping and geometry."""
    root = etree.fromstring(source)
    group_tag = "{http://www.w3.org/2000/svg}g"
    for group in reversed(root.findall(".//" + group_tag)):
        attrs = {key: value for key, value in group.attrib.items() if key != "id"}
        if not set(attrs) <= {"style", "transform", "clip-path"}:
            continue
        if any(set(attrs).intersection(child.attrib) for child in group):
            continue
        parent = group.getparent()
        pos = parent.index(group)
        for i, child in enumerate(list(group)):
            child.attrib.update(attrs)
            parent.insert(pos + i, child)
        parent.remove(group)
    return etree.tostring(root, encoding="utf-8", xml_declaration=True)


def make_figure():
    meta, means, strength, example, offsets = read_measurements()
    style()
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(3, 3, figsize=(13.6, 7.65),
                             gridspec_kw={"width_ratios": [1, 1, 0.91]})
    fig.subplots_adjust(left=0.074, right=0.987, bottom=0.149, top=0.765, wspace=0.239, hspace=0.29)
    fig.text(0.042, 0.969, "M2 实测切削信号的整体统计与局部波动",
             fontsize=20.3, weight="bold", va="top", color=INK)
    fig.text(0.043, 0.906, "T4、T5、T6 各 928 个实测切片，每个切片含 4,096 个采样点。",
             fontsize=11, color=MUTED, va="top")
    fig.legend(handles=stage_keys(), ncol=3, loc="upper right", bbox_to_anchor=(0.988, 0.963),
               handlelength=1.12, handleheight=0.86, handletextpad=0.50, columnspacing=1.18,
               fontsize=11.3, borderaxespad=0)

    headings = [
        ("(a)  整段均值", "保留正负方向，按刀具与磨损阶段分组"),
        ("(b)  短窗波动强度", "去整段均值后，取 7 个短窗均方根的平均值"),
        ("(c)  窗口均值偏移", f"T5 中期实测示例 · 第 {int(example.run)} 次加工"),
    ]
    for ax, (title, detail) in zip(axes[0], headings):
        xpos = ax.get_position().x0
        fig.text(xpos, 0.844, title, fontsize=14.0, weight="bold", va="top")
        fig.text(xpos, 0.800, detail, fontsize=9.0, color=MUTED, va="top")

    global_limits = [(0, 587), (-58, 275), (-86, 48)]
    global_ticks = [[0, 150, 300, 450], [0, 100, 200], [-60, -30, 0, 30]]
    strength_limits = [(0, 215), (0, 398), (0, 97)]
    strength_ticks = [[0, 50, 100, 150, 200], [0, 100, 200, 300], [0, 25, 50, 75]]
    for i, (global_ax, strength_ax, window_ax) in enumerate(axes):
        draw_grouped(global_ax, meta, means[:, i])
        draw_grouped(strength_ax, meta, strength[:, i])
        draw_windows(window_ax, offsets[i])
        global_ax.set(ylim=global_limits[i], yticks=global_ticks[i])
        strength_ax.set(ylim=strength_limits[i], yticks=strength_ticks[i])
        window_ax.set(ylim=(-4.7, 4.7), yticks=[-4, -2, 0, 2, 4])
        global_ax.set_ylabel(f"$F_{'xyz'[i]}$  (N)", fontsize=13, labelpad=7)
        for ax in (global_ax, strength_ax, window_ax):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=0.65, zorder=0)
            ax.axhline(0, color=ZERO_COLOR, lw=0.87, zorder=1, clip_on=False)
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="y", labelsize=9.0, pad=4)
            ax.tick_params(axis="x", labelbottom=i == 2, labelsize=10.5, pad=3)
    for ax, label in zip(axes[2], ("刀具", "刀具", "短窗序号（按时间先后）")):
        ax.set_xlabel(label, fontsize=10.3, labelpad=4)

    fig.text(0.043, 0.042,
             "前两栏柱高为组内切片均值，误差线为 ±1 个标准差。短窗长 1,024 点，步长 512 点。右栏零线对应示例切片的整段均值。各栏单位均为 N。",
             color=MUTED, fontsize=9.4, va="bottom")
    out = Path(FIGURES) / NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    buffer = BytesIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None,
                "Title": "M2 实测切削信号的整体统计与局部波动",
                "Description": f"2,784 measured M2 slices, 4,096 points/slice. Local illustration {example.file}."})
    out.with_suffix(".svg").write_bytes(editable_svg(buffer.getvalue()))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"{out.name} | {len(meta)} real slices | example {example.file}")


if __name__ == "__main__":
    make_figure()
