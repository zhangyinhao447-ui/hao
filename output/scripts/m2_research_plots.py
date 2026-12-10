"""M2 grouped forces, matched ablations and fold-wise real/generated t-SNE panels."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from m2_embedding_data import (
    ARCHIVE, COORD_FILE, DATA, FIGURES, LABELS, REAL, SEED, build_embeddings,
)


TOOLS = (4, 5, 6)
STAGE_COLORS = ("#316399", "#C8792A", "#30816C")
STAGE_DARK = ("#234E7E", "#9B5720", "#216551")
INK, MUTED, GRID, EDGE = "#203541", "#536574", "#DEE6EB", "#ACBAC4"
METRICS = [("accuracy", "准确率", "#245B90", "o", "-"),
           ("macro_f1", "宏平均 F1", "#B96828", "s", (0, (4, 2)))]
METHODS = ["real", "interp", "single", "two", "res3"]
NAMES = ["仅实测", "纯插值", "单阶段 GAN", "原两阶段 GAN", "力修正核心"]


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    chinese = next(f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "SimSun"] if f in fonts)
    plt.rcParams.update({
        "font.family": [chinese, "DejaVu Sans"], "font.size": 10.5,
        "mathtext.fontset": "stixsans", "axes.unicode_minus": True,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": EDGE, "axes.linewidth": 0.7, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 5, "ytick.major.pad": 5,
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "svg.fonttype": "none", "svg.hashsalt": "m2-scientific-figures",
        "pdf.fonttype": 42,
    })


def save(fig, filename):
    fig.savefig(FIGURES / (filename + ".svg"), metadata={"Date": None})
    fig.savefig(FIGURES / (filename + ".png"), dpi=320)
    plt.close(fig)


def stage_keys():
    return [Patch(facecolor=c, edgecolor="none", label=s) for s, c in zip(LABELS, STAGE_COLORS)]


def heading(fig, title, subtitle, left=0.06):
    fig.text(left, 0.963, title, fontweight="bold", fontsize=17.5, va="top")
    fig.text(left, 0.887, subtitle, fontsize=9.8, color=MUTED, va="top")


def force_bar():
    meta = pd.read_csv(REAL / "per_tool_wear_stage_labels.csv")
    names = ["Fx", "Fy", "Fz"]
    raw = np.load(REAL / "force_means.npy")
    assert raw.shape == (len(meta), 3) == (2784, 3) and np.isfinite(raw).all()
    meta[names] = raw[meta.signal_row].astype(np.float64)
    long = meta.melt(id_vars=["tool", "stage_code"], value_vars=names, var_name="axis", value_name="force_N")
    tbl = long.groupby(["axis", "tool", "stage_code"]).force_N.agg(["size", "mean", "std"]).reset_index()
    check_n = tbl[tbl.axis == "Fx"].pivot(index="tool", columns="stage_code", values="size")
    np.testing.assert_array_equal(check_n.to_numpy(), [[39,676,213],[39,713,176],[36,696,196]])
    tbl.assign(阶段=tbl.stage_code.map(dict(enumerate(LABELS)))).to_csv(
        DATA / "分组柱状图统计.csv", index=False, encoding="utf-8-sig", float_format="%.7f")

    fig, axes = plt.subplots(3, 1, figsize=(8.45, 6.38), sharex=True)
    fig.subplots_adjust(left=0.112, right=0.979, bottom=0.081, top=0.837, hspace=0.26)
    heading(fig, "各磨损阶段的三向平均切削力", "M2 实测切片，每把刀 928 条。柱高为均值，误差线为 ±1 个样本标准差。")
    fig.legend(handles=stage_keys(), loc="upper right", bbox_to_anchor=(0.978, 0.965), fontsize=10,
               ncol=3, handlelength=1.0, handletextpad=0.45, columnspacing=1.1, borderaxespad=0)
    limits = [(0, 570), (-61, 275), (-85, 48)]
    ticks = [[0, 150, 300, 450], [0, 100, 200], [-60, -30, 0, 30]]
    for i, (axis_name, ax) in enumerate(zip(names, axes)):
        ax.set_xlim(-0.53, 2.53)
        ax.set_ylim(limits[i])
        ax.set_yticks(ticks[i])
        ax.tick_params(axis="y", labelsize=9.2)
        ax.grid(axis="y", color=GRID, lw=0.63)
        ax.axhline(0, color="#80939F", linewidth=0.82)
        ax.spines["bottom"].set_visible(i == 0)
        ax.set_ylabel(f"$F_{'xyz'[i]}$  (N)", fontsize=12.3, labelpad=7)
        for stage in range(3):
            rows = tbl.loc[(tbl.axis == axis_name) & (tbl.stage_code == stage)].sort_values("tool")
            cx = np.arange(3) + (stage - 1) * 0.235
            mu, sd = rows["mean"].to_numpy(), rows["std"].to_numpy()
            ax.bar(cx, mu, width=0.193, color=STAGE_COLORS[stage], edgecolor="none", zorder=2)
            ax.errorbar(cx, mu, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.86, capsize=3.0,
                        capthick=0.86, zorder=3)
            for px, center, spread in zip(cx, mu, sd):
                sign = 1 if center >= 0 else -1
                ax.annotate(f"{center:.1f}".replace("-", "−"), (px, center + sign * spread),
                            xytext=(0, 2.5 * sign), textcoords="offset points",
                            va="bottom" if sign == 1 else "top", ha="center", fontsize=8.3,
                            color=STAGE_DARK[stage], annotation_clip=False)
    axes[-1].set_xticks(range(3), ["T4", "T5", "T6"], fontweight="bold")
    axes[-1].set_xlabel("刀具", fontsize=9.8, labelpad=3)
    save(fig, "01_分刀具分阶段三向平均力_柱状图")


def performance_line():
    total = pd.read_csv(ARCHIVE / "总体指标.csv")
    metrics = ["accuracy", "macro_f1"]
    selected = total.loc[(total.policy == "natural") & (total["mode"] == "uda")].set_index("arm").loc[METHODS, metrics]
    per_seed = pd.read_csv(ARCHIVE / "逐刀逐种子指标.csv")
    rows = per_seed.loc[(per_seed.policy == "natural") & (per_seed["mode"] == "uda") & per_seed.arm.isin(METHODS)]
    assert sorted(rows.tool.unique()) == list(TOOLS)
    verified = rows.groupby(["arm", "tool"])[metrics].mean().groupby(level="arm").mean().loc[METHODS]
    np.testing.assert_allclose(verified, selected, rtol=0, atol=1e-10)
    selected.assign(方法=NAMES).to_csv(DATA / "折线图等权指标.csv", encoding="utf-8-sig", float_format="%.9f")

    fig, ax = plt.subplots(figsize=(7.95, 4.75))
    fig.subplots_adjust(left=0.106, right=0.975, top=0.77, bottom=0.16)
    heading(fig, "不同增强方法的跨刀具识别效果", "M2 全量源刀训练 · 两轮域适应 · 各刀先对不同种子的指标取均值，再对三刀等权平均")
    x = np.arange(len(METHODS))
    for key, label, color, marker, ls in METRICS:
        values = selected[key].to_numpy()
        ax.plot(x, values, lw=2.1, color=color, ls=ls, marker=marker, ms=7.0,
                markeredgewidth=1.1, markeredgecolor="white", label=label, zorder=3)
        up = key == "accuracy"
        for i, v in enumerate(values):
            ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 8.0 if up else -9.0), textcoords="offset points",
                        ha="center", va="bottom" if up else "top", color=color, fontsize=10.6, fontweight="bold")
    ax.set(ylim=(84.25, 96.85), xlim=(-0.27, 4.27))
    ax.set_yticks([86, 88, 90, 92, 94, 96])
    ax.set_xticks(x, NAMES, fontsize=10.1)
    ax.set_ylabel("三刀等权均值（%）", fontsize=10.7)
    ax.set_xlabel("训练集增强方式", fontsize=9.6, color=MUTED, labelpad=7)
    ax.grid(axis="y", color=GRID, lw=0.65)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.974, 0.96),
               ncol=2, fontsize=10.0, columnspacing=1.2, handlelength=2.0, handletextpad=0.5, borderaxespad=0)
    save(fig, "02_跨刀具增强方法对比_折线图")


def tsne_plot(table, feature, title, filename, dimension):
    fig, axes = plt.subplots(2, 3, figsize=(10.05, 7.05))
    fig.subplots_adjust(left=0.117, right=0.977, top=0.807, bottom=0.115, wspace=0.12, hspace=0.12)
    fig.text(0.039, 0.967, title, fontweight="bold", fontsize=17.5, va="top")
    fig.text(0.039, 0.906, f"两阶段 GAN（三向平均力修正插值核心） · {dimension} 维输入 · 生成器种子 {SEED}",
             fontsize=9.8, color=MUTED, va="top")
    fig.legend(handles=stage_keys(), loc="upper right", bbox_to_anchor=(0.979, 0.968), fontsize=10.2,
               ncol=3, handlelength=1.0, handletextpad=0.45, columnspacing=0.95, borderaxespad=0)
    sym = [Line2D([], [], ls="", marker="o", ms=5.0, color="#A6B4BE", label="实测位置参照"),
           Line2D([], [], ls="", marker="D", ms=6.6, markerfacecolor="none", markeredgewidth=1.1,
                  color="#354B5D", label="GAN 生成样本")]
    fig.legend(handles=sym, loc="upper right", bbox_to_anchor=(0.979, 0.912), ncol=2, fontsize=9.5,
               columnspacing=1.05, handlelength=1.2, handletextpad=0.4, borderaxespad=0)
    for col_i, held in enumerate(TOOLS):
        upper, lower = axes[:, col_i]
        part = table[table["留出刀"] == f"T{held}"]
        xy = part[[feature + "_1", feature + "_2"]].to_numpy()
        real, fake = part["来源"] == "实测", part["来源"] == "生成"
        assert real.sum() == 1856 and fake.sum() == {4:224, 5:243, 6:234}[held]
        for stage in (1, 0, 2):
            mask = real & (part["阶段"] == LABELS[stage])
            pos = xy[mask]
            upper.scatter(pos[:, 0], pos[:, 1], s=7.5 if stage == 1 else 11,
                          facecolor=STAGE_COLORS[stage], edgecolors="none",
                          alpha=0.44 if stage == 1 else 0.73, zorder=2)
        reference = xy[real]
        lower.scatter(reference[:, 0], reference[:, 1], s=6, facecolor="#93A6B2",
                      edgecolors="none", alpha=0.38, zorder=2)
        for stage in (0, 2):
            pos = xy[fake & (part["阶段"] == LABELS[stage])]
            lower.scatter(pos[:, 0], pos[:, 1], s=16.5, marker="D", facecolors="none",
                          edgecolors=STAGE_DARK[stage], linewidths=0.76, alpha=0.92, zorder=3)
        extent_min, extent_max = xy.min(0), xy.max(0)
        middle = (extent_min + extent_max) / 2
        radius = max(extent_max - extent_min) * 0.55
        for ax in (upper, lower):
            ax.set_xlim(middle[0] - radius, middle[0] + radius)
            ax.set_ylim(middle[1] - radius, middle[1] + radius)
            ax.set_aspect("equal", adjustable="box")
            ax.set_facecolor("#FBFCFD")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(True)
                ax.spines[sp].set_edgecolor("#DAE3E8")
                ax.spines[sp].set_linewidth(0.55)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10], prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10], prune="both"))
            ax.tick_params(labelsize=7.8, pad=2.5)
            ax.grid(color="#E5EBEF", linewidth=0.48)
        upper.tick_params(labelbottom=False)
        lower.set_xlabel("t-SNE 1", fontsize=9.15, color=MUTED, labelpad=3)
        source = "、".join(f"T{v}" for v in TOOLS if v != held)
        upper.set_title(f"留出 T{held}  ·  源刀 {source}", pad=16.5, fontsize=11.1, fontweight="bold")
        upper.text(0.5, 1.016, f"实测 1 856 条  /  生成 {fake.sum()} 条", transform=upper.transAxes,
                   ha="center", va="bottom", color=MUTED, fontsize=8.6)
        np.testing.assert_allclose(upper.get_xlim(), lower.get_xlim())
        np.testing.assert_allclose(upper.get_ylim(), lower.get_ylim())
    for row_i, name in enumerate(["实测\n样本", "生成\n样本"]):
        ax = axes[row_i, 0]
        ax.set_ylabel("t-SNE 2", fontsize=9.4, color=MUTED, labelpad=2)
        pos = ax.get_position()
        fig.text(0.045, (pos.y0 + pos.y1) / 2, name, ha="center", va="center",
                 fontsize=11.5, fontweight="bold", linespacing=1.35)
    fig.text(0.039, 0.035, "同一列的实测与生成样本共同降维，上下两排共用坐标。下排灰点标出实测位置，中期仅有实测样本。",
             fontsize=9.0, color=MUTED, va="bottom")
    save(fig, filename)


def main():
    style()
    DATA.mkdir(parents=True, exist_ok=True)
    force_bar()
    performance_line()
    if not COORD_FILE.is_file():
        build_embeddings()
    table = pd.read_csv(COORD_FILE)
    tsne_plot(table, "三向力", "三向平均力的 t-SNE 分布", "03_实测与生成三向平均力_tSNE", 3)
    tsne_plot(table, "核心", "Tucker 核心的 t-SNE 分布", "04_实测与生成Tucker核心_tSNE", 30)


if __name__ == "__main__":
    main()
