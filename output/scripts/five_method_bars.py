"""Draw the two M2/PHM figures from the archived, file-level predictions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[2]
ABLATION = ROOT / '多机床铣削磨损_M2' / 'PHM扩展方案整刀复验'
FIRST = ROOT / '作者源码_整刀校准对比'
SECOND = ROOT / '公开源码_三项留刀对比'
OUTPUT = ROOT / 'output' / '五种方法对比图'
BASE = 'A_仅三均值'
FULL = 'D_PHM扩展完整方案'
METHODS = ['Baseline (A)', 'Hi-MDTCN', 'CDAGAN', 'DFD', 'Ours']
COLORS = ['#fd9ca1', '#fde389', '#ef9f6d', '#92d38a', '#489dd5']
TOOLS = {'M2': ('T4', 'T5', 'T6'), 'PHM': ('C1', 'C4', 'C6')}
N_FILES = {'M2': 928, 'PHM': 315}
SEEDS = [42, 2026, 3407]
KEY = ['数据集', '刀具', '种子', '行号', '文件', '真实阶段']
METRICS = ['Accuracy', 'Macro-F1']


def aligned_predictions():
    a = pd.read_csv(ABLATION / '逐文件预测.csv', usecols=KEY + [BASE, FULL])
    b = pd.read_csv(FIRST / '逐文件预测.csv', usecols=[
        '数据集', '留出刀', '种子', '行号', '文件', '真值',
        'Hi-MDTCN_整刀校准', 'CDAGAN_整刀校准', '完整方案_整刀校准'])
    b['刀具'] = b['数据集'].map({'M2': 'T', 'PHM': 'C'}) + b['留出刀'].astype(str)
    b = b.rename(columns={'真值': '真实阶段', 'Hi-MDTCN_整刀校准': 'Hi-MDTCN', 'CDAGAN_整刀校准': 'CDAGAN'})
    c = pd.read_csv(SECOND / '逐文件预测.csv', usecols=[
        '数据集', '测试刀', '种子', 'signal_row', 'file', 'stage_code', '读出', 'DFD', '原方案'])
    c = c.loc[c['读出'].eq('校准后')].rename(columns={
        '测试刀': '刀具', 'signal_row': '行号', 'file': '文件', 'stage_code': '真实阶段'})

    expected = len(SEEDS) * sum(len(tools) * N_FILES[d] for d, tools in TOOLS.items())
    merged = a.merge(b, on=KEY, validate='one_to_one').merge(c, on=KEY, validate='one_to_one')
    assert len(merged) == len(a) == len(b) == len(c) == expected
    for column in ['完整方案_整刀校准', '原方案']:
        np.testing.assert_array_equal(merged[FULL], merged[column])
    return merged.rename(columns={BASE: METHODS[0], FULL: METHODS[-1]})


def summarize(frame, methods=METHODS):
    records = []
    for dataset, tools in TOOLS.items():
        for tool in tools:
            for seed in SEEDS:
                fold = frame.loc[frame['数据集'].eq(dataset) & frame['刀具'].eq(tool) & frame['种子'].eq(seed)]
                assert len(fold) == fold['行号'].nunique() == N_FILES[dataset]
                truth = fold['真实阶段'].to_numpy()
                np.testing.assert_array_equal(np.unique(truth), [0, 1, 2])
                for method in methods:
                    pred = fold[method].to_numpy()
                    assert np.isin(pred, [0, 1, 2]).all()
                    accuracy = 100 * accuracy_score(truth, pred)
                    macro = 100 * f1_score(truth, pred, labels=[0, 1, 2], average='macro', zero_division=0)
                    records.append([dataset, tool, seed, method, accuracy, macro])
    folds = pd.DataFrame(records, columns=['数据集', '刀具', '种子', '方法', *METRICS])
    per_tool = folds.groupby(['数据集', '刀具', '方法'])[METRICS].mean()
    return per_tool.groupby(['数据集', '方法']).agg(['mean', 'std'])


def verify_summary(stats):
    a = pd.read_csv(ABLATION / '双数据集四组消融.csv').rename(columns={'组别': '方法'})
    a = a.loc[a['方法'].isin([BASE, FULL])].replace({'方法': {BASE: METHODS[0], FULL: METHODS[-1]}})
    b = pd.read_csv(FIRST / '总表.csv')
    b = b.loc[b['判决方式'].eq('整刀校准') & b['方法'].isin(['Hi-MDTCN', 'CDAGAN'])]
    c = pd.read_csv(SECOND / '总体指标.csv')
    c = c.loc[c['读出'].eq('校准后') & c['方法'].eq('DFD')]
    reported = pd.concat([a, b, c]).set_index(['数据集', '方法']).sort_index()
    pd.testing.assert_index_equal(reported.index, stats.index)
    for metric, column in [('Accuracy', '准确率'), ('Macro-F1', 'Macro-F1')]:
        np.testing.assert_allclose(stats[(metric, 'mean')], reported[column], atol=1e-7, rtol=0)


def draw(stats, metric, filename, methods=METHODS, colors=COLORS, output=OUTPUT):
    assert len(methods) == len(colors)
    fig, axes = plt.subplots(1, 2, figsize=(7.9 + (len(methods) - 5) * 1.15, 4.5))
    fig.subplots_adjust(left=.092, right=.986, top=.888, bottom=.278, wspace=.225)
    positions = np.arange(len(methods))
    upper = max(105, np.ceil((stats[(metric, 'mean')] + stats[(metric, 'std')]).max() + 4))
    lower = min(30, max(0, 10 * np.floor((stats[(metric, 'mean')] - stats[(metric, 'std')]).min() / 10)))
    for ax, dataset, title in zip(axes, TOOLS, ['M2', 'PHM 2010']):
        block = stats.loc[dataset].reindex(methods)
        means = block[(metric, 'mean')].to_numpy()
        errors = block[(metric, 'std')].to_numpy()
        ax.bar(positions, means, width=.78, color=colors, edgecolor='none', zorder=2)
        ax.errorbar(positions, means, yerr=errors, fmt='none', ecolor='#161616',
                    elinewidth=.85, capsize=3.8, capthick=.85, zorder=3)
        for x, value, sd in zip(positions, means, errors):
            ax.annotate(f'{value:.2f}', (x, value + sd), xytext=(0, 2.7),
                        textcoords='offset points', ha='center', va='bottom', fontsize=10.5)
        ax.set(xlim=(-.62, len(methods) - .37), ylim=(lower, upper), yticks=np.arange(lower, 101, 10))
        ax.set_xticks(positions, methods, rotation=43, ha='right', rotation_mode='anchor')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=5)
        ax.spines[['top', 'right']].set_visible(False)
        for spine in ['bottom', 'left']:
            ax.spines[spine].set_color('#555555')
            ax.spines[spine].set_linewidth(.8)
        ax.tick_params(direction='out', width=.7, length=2.8, color='#555555', labelsize=11.3, pad=2)
        ax.grid(False)
    axes[0].set_ylabel(f'{metric} (%)', fontsize=13.5, fontweight='bold', labelpad=5)
    others = 'The other four methods' if len(methods) == 5 else 'All other methods'
    fig.text(.51, .052, f'Baseline (A) uses per-cut decisions from mean forces. {others} use whole-tool calibration.\n'
             'Error bars show ±1 SD across the three held-out tools in each dataset.',
             ha='center', va='center', fontsize=9.2, linespacing=1.13, color='#313131')
    for ext in ['png', 'svg']:
        fig.savefig(output / f'{filename}.{ext}', dpi=400, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    font_manager.findfont('Times New Roman', fallback_to_default=False)
    plt.rcParams.update({'font.family': 'Times New Roman', 'svg.fonttype': 'none',
                         'svg.hashsalt': 'm2-phm-five-method-comparison', 'axes.unicode_minus': False})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stats = summarize(aligned_predictions())
    verify_summary(stats)
    draw(stats, 'Accuracy', '准确率对比')
    draw(stats, 'Macro-F1', 'Macro-F1均值对比')
    print(stats.round(4).to_string())
