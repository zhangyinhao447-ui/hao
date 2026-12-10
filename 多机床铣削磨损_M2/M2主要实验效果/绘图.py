"""从 M2 已归档的逐刀评分绘制相同条件下的实验对照。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
M2 = OUT.parent
EIGHT = "阶段约束张量迁移_八轮实验"
FIX = "完整方案诊断与修正_v1"
LATEST = "T5早中期误判_仅晚期校正"
METRICS = ["准确率", "宏平均 F1"]
BLUE, ORANGE = "#2465A4", "#CA661F"
INK, MUTED, GRID = "#263E50", "#526879", "#E0E8ED"


def read_scores(folder, keys, columns):
    summary = pd.read_csv(M2 / folder / "总体效果.csv").rename(columns=columns)
    folds = pd.read_csv(M2 / folder / "逐刀效果.csv").rename(columns=columns)
    summary = summary.set_index(keys)[METRICS].sort_index()
    assert summary.index.is_unique
    assert set(folds["测试刀"]) == {4, 5, 6}
    assert not folds.duplicated(keys + ["测试刀"]).any()
    grouped = folds.groupby(keys)
    assert grouped.size().eq(3).all()
    by_tool_mean = grouped[METRICS].mean().sort_index()
    assert summary.index.equals(by_tool_mean.index)
    np.testing.assert_allclose(summary, by_tool_mean, rtol=0, atol=2e-7)
    return summary


def chart_data():
    initial = read_scores(EIGHT, ["方法"], {"Macro-F1": "宏平均 F1"})
    current = read_scores(LATEST, ["arm", "readout"],
                          {"acc": "准确率", "macro": "宏平均 F1", "held": "测试刀"})
    audit = pd.read_csv(M2 / FIX / "总体效果.csv").set_index("method")
    for key, values in [("old_H", initial.loc["mono"]),
                        ("guard_H", current.loc[("mono", "old")])]:
        np.testing.assert_allclose(audit.loc[key, ["acc", "macro"]], values,
                                   rtol=0, atol=2e-7)

    groups = [
        ("局部波动表征", [
            ("仅整体统计", EIGHT, "A", initial.loc["A"]),
            ("整体统计\n＋源刀 Tucker", EIGHT, "B", initial.loc["B"]),
        ]),
        ("晚期样本增强", [
            ("仅实测样本", LATEST, "real/pred", current.loc[("real", "pred")]),
            ("晚期纯插值", LATEST, "wear/pred", current.loc[("wear", "pred")]),
            ("晚期插值＋\n两阶段 GAN", LATEST, "mono/pred", current.loc[("mono", "pred")]),
        ]),
        ("早中期判决修正", [
            ("原三类\n融合判决", EIGHT, "mono", initial.loc["mono"]),
            ("实测模型\n区分早中期", LATEST, "mono/old", current.loc[("mono", "old")]),
            ("增加源刀\n近邻校正", LATEST, "mono/pred", current.loc[("mono", "pred")]),
        ]),
    ]
    rows = []
    for group, points in groups:
        values = np.array([score.to_numpy() for _, _, _, score in points])
        assert (np.diff(values, axis=0) > 0).all(), group
        for label, folder, key, score in points:
            rows.append({"对照": group, "横轴标签": label, **score.to_dict(),
                         "原始评分表": folder + "/总体效果.csv", "配置": key})
    return pd.DataFrame(rows)


def plot_lines(ax, points, ylimits, yticks, show_y=True):
    x = np.arange(len(points))
    for metric, color, marker, stroke, shift, vertical, textcolor in [
        ("准确率", BLUE, "o", "-", 6, "bottom", "#1B578D"),
        ("宏平均 F1", ORANGE, "s", (0, (3, 2)), -7, "top", "#A54D14"),
    ]:
        values = points[metric].to_numpy()
        ax.plot(x, values, color=color, marker=marker, linestyle=stroke,
                linewidth=2.0, markersize=6.8, markeredgecolor="white", markeredgewidth=0.8,
                zorder=3, label=metric)
        for i, value in enumerate(values):
            ax.annotate(f"{value:.2f}", (i, value), xytext=(0, shift), textcoords="offset points",
                        ha="center", va=vertical, fontsize=10.5, color=textcolor,
                        fontweight="bold", zorder=4)
    ax.set(ylim=ylimits, yticks=yticks, xlim=(-0.33, len(x)-0.67))
    ax.set_xticks(x, labels=points["横轴标签"].tolist())
    ax.tick_params(axis="x", colors=INK, length=0, pad=8, labelsize=10.2)
    ax.tick_params(axis="y", colors=MUTED, length=0, pad=5, labelsize=9.6, labelleft=show_y)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(show_y)
    for name in ("bottom", "left"):
        ax.spines[name].set_color("#B5C2CC")
        ax.spines[name].set_linewidth(0.85)
    if show_y:
        ax.set_ylabel("三刀平均指标（%）", color=INK, fontsize=11, labelpad=8)


def legend(fig, x, y, size):
    handles = [Line2D([], [], color=BLUE, marker="o", lw=2.0, ms=6.5),
               Line2D([], [], color=ORANGE, marker="s", lw=2.0, ms=6.0, ls=(0, (3, 2)))]
    fig.legend(handles, METRICS, loc="upper right", bbox_to_anchor=(x, y),
               frameon=False, ncol=2, fontsize=size, handlelength=2.0,
               handletextpad=0.55, columnspacing=1.3, borderaxespad=0, labelcolor=INK)


def save(fig, stem):
    fig.savefig(OUT / (stem + ".svg"), facecolor="white")
    fig.savefig(OUT / (stem + ".png"), dpi=300, facecolor="white")
    plt.close(fig)


def overview(points):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 5.8),
                             gridspec_kw={"width_ratios": [1.85, 2.8, 2.8]})
    fig.subplots_adjust(left=0.078, right=0.985, top=0.740, bottom=0.225, wspace=0.12)
    fig.text(0.077, 0.935, "M2 跨刀具磨损阶段识别的主要实验结果",
             ha="left", va="center", fontsize=18.4, weight="bold", color=INK)
    legend(fig, 0.982, 0.957, 10.8)
    notes = ["仅实测样本，固定原判决规则", "固定同一套早中期校正规则", "固定同一批晚期合成样本"]
    for i, (name, subset) in enumerate(points.groupby("对照", sort=False)):
        ax = axes[i]
        ax.text(0.5, 1.19, name, transform=ax.transAxes, ha="center", va="center",
                fontsize=13.5, fontweight="bold", color=INK)
        ax.text(0.5, 1.075, notes[i], transform=ax.transAxes, ha="center", va="center",
                fontsize=9.7, color=MUTED)
        plot_lines(ax, subset, (83.0, 97.6), np.arange(84, 97, 2), show_y=(i == 0))
    fig.text(0.078, 0.056, "T4、T5、T6 轮流整刀留出。GAN 指标先对三个种子取均值，再对三把刀等权平均。各分区独立比较。",
             ha="left", fontsize=9.2, color=MUTED)
    fig.text(0.078, 0.020, "两阶段 GAN 含单调性损失。单阶段 GAN 的准确率相同，宏平均 F1 高 0.003 个百分点。",
             ha="left", fontsize=9.2, color=MUTED)
    save(fig, "M2主要实验效果")


def augmentation(points):
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    fig.subplots_adjust(left=0.111, right=0.975, top=0.805, bottom=0.235)
    fig.text(0.11, 0.925, "M2 晚期样本增强效果", ha="left", va="center",
             fontsize=17, fontweight="bold", color=INK)
    legend(fig, 0.975, 0.96, 10.2)
    subset = points.loc[points["对照"] == "晚期样本增强"].copy()
    subset["横轴标签"] = subset["横轴标签"].str.replace("\n", "", regex=False)
    plot_lines(ax, subset, (90.6, 97.05), np.arange(91, 98, 1))
    ax.set_xlabel("训练集增强方式", fontsize=10.5, color=INK, labelpad=9)
    fig.text(0.111, 0.037, "三组共用早中期校正规则。两阶段 GAN 含单调性损失，与单阶段 GAN 的准确率相同。",
             fontsize=9.0, color=MUTED)
    save(fig, "M2晚期增强效果")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans", "sans-serif"],
                         "svg.fonttype": "none", "svg.hashsalt": "M2-matched-experiments",
                         "axes.unicode_minus": False, "figure.facecolor": "white"})
    data = chart_data()
    overview(data)
    augmentation(data)
    data.assign(横轴标签=data["横轴标签"].str.replace("\n", "", regex=False)).to_csv(
        OUT / "绘图数据.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
