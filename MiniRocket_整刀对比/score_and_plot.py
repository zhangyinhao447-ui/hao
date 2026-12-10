"""Verify locked folds, score against real labels, and extend the two existing charts."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PREVIOUS = WORK / '公开源码_三项留刀对比'
sys.path[:0] = [str(PREVIOUS), str(WORK / 'output' / 'scripts')]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from common import CACHE, SETS, SEEDS, digest, dump, read, valid
from score_report import METRICS, TRUTH, metrics
import five_method_bars as chart

FIGURES = WORK / 'output' / '六种方法对比图'
METHOD = 'MiniRocket'
READOUTS = {'校准前': ('direct', '完整方案_直接分类'), '校准后': ('confirmed_primary', '完整方案_整刀校准')}
COMMIT = '0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6'


def csv(frame, name):
    frame.to_csv(HERE / (name + '.csv'), encoding='utf-8-sig', index=False, float_format='%.9f')


def table(frame):
    def fmt(value):
        return f'{value:.3f}' if isinstance(value, (float, np.floating)) else str(value)
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |', '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |',
                      *['| ' + ' | '.join(map(fmt, row)) + ' |' for row in frame.itertuples(index=False, name=None)]])


def verify_artifacts():
    receipts = {}
    configs = []
    for ds, cutters in SETS.items():
        for held in cutters:
            source_labels = pd.read_csv(CACHE / f'{ds}_source_{held}.csv').set_index('signal_row')
            for seed in SEEDS:
                folder = HERE / 'unified' / METHOD / ds / f'held_{held}' / str(seed)
                lock = read(folder / 'source_lock.json')
                source = sorted(set(cutters) - {held})
                assert source == lock['source']
                scores = np.mean(lock['per_direction_macro_f1'], axis=0)
                best = int(np.flatnonzero(np.isclose(scores, scores.max(), atol=1e-12, rtol=0))[-1])
                np.testing.assert_allclose(scores, lock['source_macro_f1'])
                assert lock['selected_epoch'] == best and lock['alpha_grid'][best] == lock['selected_alpha']
                np.testing.assert_allclose(lock['alpha_grid'], np.logspace(-3,3,10))
                for i, donor in enumerate(source):
                    inner = folder / f'from_{donor}_{lock["normalization"]}.npz'
                    assert valid(inner) and digest(inner) == lock['validation_sha256'][i]
                    with np.load(inner) as pack:
                        reference = source_labels.loc[pack['ids']]
                        assert set(reference.tool) == set(source) - {donor}
                        verified = [f1_score(reference.stage_code, pack[f'score_{slot}'].argmax(1),
                                             labels=[0,1,2], average='macro', zero_division=0) for slot in range(10)]
                        np.testing.assert_allclose(verified, lock['per_direction_macro_f1'][i], atol=1e-12)
                    cache = HERE / 'single_source' / ds / str(donor) / f'{seed}.npz'
                    assert valid(cache) and read(inner.with_suffix('.json'))['single_source_sha'] == digest(cache)
                    inner_model = cache.with_name(cache.stem + '_model.npz')
                    assert valid(inner_model) and read(cache.with_suffix('.json'))['model_sha'] == digest(inner_model)
                    assert read(cache.with_suffix('.json'))['identity']['source'] == [donor]
                outer = folder / 'outer.npz'
                model = folder / 'outer_model.npz'
                assert valid(outer) and valid(model)
                train_sign = read(outer.with_suffix('.json'))
                assert train_sign['model_sha'] == digest(model) and train_sign['identity']['source'] == source
                final = HERE / 'calibrated' / ds / str(held) / f'{METHOD}_{seed}.npz'
                sign = read(final.with_suffix('.json'))
                assert digest(final) == sign['result'] and sign['input_class_scores'] == digest(outer)
                assert sign['source_lock'] == digest(folder / 'source_lock.json')
                previous = read(PREVIOUS / 'calibrated' / ds / str(held) / f'DFD_{seed}.json')
                for name in ['shared_geometry', 'decoder', 'cached_driver']:
                    assert previous[name] == sign[name]
                with np.load(outer) as raw, np.load(final) as sealed:
                    np.testing.assert_array_equal(raw['ids'], sealed['ids'])
                    np.testing.assert_array_equal(raw[f'score_{best}'].argmax(1), sealed['direct'])
                receipts[f'{ds}/{held}/{seed}'] = dict(model=train_sign['model_sha'], outer=sign['input_class_scores'],
                                                       calibration=sign['result'], geometry=sign['shared_geometry'])
                configs.append({'数据集':ds, '测试刀':('T' if ds=='M2' else 'C') + str(held), '种子':seed,
                                '源刀':','.join(map(str, source)), '岭回归正则系数':lock['selected_alpha'],
                                '源刀互验Macro-F1(%)':scores[best] * 100})
    assert len(receipts) == 18
    csv(pd.DataFrame(configs), '源刀选参')
    return receipts


def score():
    reference = pd.read_csv(WORK / '作者源码_整刀校准对比' / '逐文件预测.csv')
    original = pd.read_csv(PREVIOUS / '逐文件预测.csv')
    rows, files = [], []
    for ds, cutters in SETS.items():
        assert digest(TRUTH[ds]) == read(WORK / '晚期噪声直生_整刀配对实验' / '评分核验.json')['truth_files'][ds]
        target_records = pd.read_csv(TRUTH[ds], usecols=['signal_row','tool','file','stage_code']).sort_values('signal_row')
        for held in cutters:
            tool = ('T' if ds == 'M2' else 'C') + str(held)
            target = target_records[target_records.tool.eq(held)]
            y = target.stage_code.to_numpy()
            for seed in SEEDS:
                cases = reference.loc[reference['数据集'].eq(ds) & reference['留出刀'].eq(held) & reference['种子'].eq(seed)].sort_values('行号')
                np.testing.assert_array_equal(cases['行号'], target.signal_row)
                np.testing.assert_array_equal(cases['文件'], target.file)
                np.testing.assert_array_equal(cases['真值'], y)
                archive = HERE / 'calibrated' / ds / str(held) / f'{METHOD}_{seed}.npz'
                with np.load(archive) as pack:
                    np.testing.assert_array_equal(pack['ids'], target.signal_row)
                    matched = pd.DataFrame({'数据集':ds, '刀具':tool, '种子':seed, '行号':pack['ids'],
                                            '文件':target.file.to_numpy(), '真实阶段':y})
                    for loc, (key, column) in READOUTS.items():
                        ours = cases[column].to_numpy()
                        other = original.loc[original['数据集'].eq(ds) & original['测试刀'].eq(tool) &
                                             original['种子'].eq(seed) & original['读出'].eq(loc)].sort_values('signal_row')
                        np.testing.assert_array_equal(other.signal_row, target.signal_row)
                        np.testing.assert_array_equal(ours, other['原方案'])
                        for name, pred in [(METHOD, pack[key]), ('本文方法', ours)]:
                            assert np.isin(pred, [0, 1, 2]).all()
                            rows.append({'数据集':ds, '测试刀':tool, '种子':seed, '读出':loc, '方法':name,
                                         '文件数':len(y), '判对数':int((pred == y).sum()), **metrics(y, pred)})
                            matched[f'{name}_{loc}'] = pred
                    files.append(matched)
    all_cases = pd.concat(files, ignore_index=True)
    assert len(all_cases) == 3 * (2784 + 945) and not all_cases.duplicated(chart.KEY).any()
    csv(all_cases, '逐文件配对预测')
    folds = pd.DataFrame(rows)
    csv(folds, '逐刀逐种子')
    by_tool = folds.groupby(['数据集','读出','测试刀','方法'], as_index=False)[METRICS].mean()
    summary = by_tool.groupby(['数据集','读出','方法'], as_index=False)[METRICS].mean()
    csv(by_tool, '逐刀均值')
    csv(summary, '总体指标')
    return all_cases, by_tool, summary


def extend_figures(cases, summary):
    previous = chart.aligned_predictions()
    curves = previous.merge(cases[chart.KEY + ['MiniRocket_校准后', '本文方法_校准后']], on=chart.KEY, validate='one_to_one')
    assert len(curves) == len(previous) == len(cases)
    np.testing.assert_array_equal(curves['Ours'], curves['本文方法_校准后'])
    curves = curves.rename(columns={'MiniRocket_校准后': METHOD})
    methods = chart.METHODS[:-1] + [METHOD, 'Ours']
    colors = chart.COLORS[:-1] + ['#bba6d6', chart.COLORS[-1]]
    stats = chart.summarize(curves, methods)
    chart.verify_summary(stats[stats.index.get_level_values('方法') != METHOD])
    for ds in SETS:
        actual = stats.loc[(ds, METHOD)]
        reported = summary[summary['读出'].eq('校准后') & summary['数据集'].eq(ds) & summary['方法'].eq(METHOD)].iloc[0]
        np.testing.assert_allclose([actual['Accuracy','mean'], actual['Macro-F1','mean']], reported[METRICS[:2]].to_numpy(float))
    data = stats.copy()
    data.columns = ['准确率均值','准确率刀间标准差','Macro-F1均值','Macro-F1刀间标准差']
    csv(data.reset_index(), '六种方法绘图数值')
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'Times New Roman','svg.fonttype':'none', 'svg.hashsalt':'six-cutter-methods'})
    for metric, name in [('Accuracy','准确率对比'), ('Macro-F1','Macro-F1均值对比')]:
        chart.draw(stats, metric, name, methods=methods, colors=colors, output=FIGURES)


def report(summary, by_tool, receipts):
    differences = []
    for (ds, loc), part in summary.groupby(['数据集','读出']):
        s = part.set_index('方法')
        d = s.loc['本文方法', METRICS] - s.loc[METHOD, METRICS]
        p = by_tool[by_tool['数据集'].eq(ds) & by_tool['读出'].eq(loc)].pivot(index='测试刀', columns='方法', values='准确率')
        directions = np.sign((p['本文方法'] - p[METHOD]).round(8))
        differences.append({'数据集':ds, '读出':loc, **d.to_dict(), '准确率胜/平/负刀数':
                            '/'.join(str(int((directions == sign).sum())) for sign in (1,0,-1))})
    delta = pd.DataFrame(differences)
    csv(delta, '本文方法减MiniRocket')
    text = [
        '# MiniRocket 多通道时序基线与跨刀具磨损阶段识别', '',
        '本次在 M2 和 PHM 2010 各自的三把刀具上，比较 MiniRocket 与当前完整方案。两个数据集各有三个留刀折，每折运行 42、2026、3407 三个随机种子。下列数值均为本地实验，单位为 %。', '',
        '## 两种读出方式的结果', '', table(summary), '',
        '每个种子、每把刀分别计算三个阶段的 Macro-F1，然后先平均同一把刀的三个种子，再对三把刀等权平均。校准后使用同一套离线整刀分界程序，允许读取整把目标刀的无标签信号。', '',
        '### 本文方法相对 MiniRocket 的差值（百分点）', '', table(delta), '',
        '### 逐把留出刀的校准后结果', '', table(by_tool.loc[by_tool['读出'].eq('校准后'), ['数据集','测试刀','方法',*METRICS]]), '',
        '## 实验设置', '',
        'MiniRocket 是一般时序分类基线。采用作者公开的多变量实现，在 3 × 4,096 点的稳定切削力原波形上学习卷积响应阈值。默认 84 个长度为 9 的固定核、最多 32 种膨胀尺度，每个切片生成 9,996 个正响应比例特征。作者的 fit 和 transform 直接执行。输入保留各轴幅值，每列输出特征按训练源数据中心化和 L2 归一化。', '',
        '分类头采用一对其余类别的岭回归。沿用作者示例的十个正则系数（10⁻³ 到 10³ 对数等距）。为保持整刀划分，以两把源刀相互验证的等权 Macro-F1 选取系数，持平时选较强正则，随后用两把源刀的全部实测数据重训。每次拟合用 scikit-learn 的 RidgeClassifier 独立核对决策分数。每次源刀单独训练得到的模型可以向两把其他刀分别预测，给某一外层折选参时只取该折两把源刀的验证分数。', '',
        'M2 每折 1,856 个有标签源文件、928 个目标文件，PHM 2010 每折 630 个有标签源切次、315 个目标切次。MiniRocket 只使用实测源数据训练。变换的 Python 和 Numba 随机状态均按本折种子设置。目标标签在最终逐文件评分时读取。整刀校准沿用对比实验冻结的共享张量坐标、物理观测和源刀先验，校准规则按 MiniRocket 在源刀上的互验预测单独确定。校准后数值衡量分类器与这一共用流程的组合效果。', '',
        '## 图表与核验', '',
        '六种方法图沿用上版定义。A 组三均值使用逐文件判决，其余五组使用整刀校准后的成绩。误差线表示三把独立测试刀之间的一个样本标准差。原图中五组数值已对照原报告核验。', '',
        '[准确率图](../output/六种方法对比图/准确率对比.png) · [Macro-F1 图](../output/六种方法对比图/Macro-F1均值对比.png)', '',
        '新增 18 组外层预测均已核对训练源刀、两次内层验证、参数文件、逐文件原始分数和校准程序校验值。按种子重新拟合的 MiniRocket 参数与 18 组归档逐项相同，逐组抽验 9 个目标文件的三类分数。完整方案的直接判决及校准判决分别与两个既有实验归档逐文件一致。准确率和 Macro-F1 均由混淆计数与 scikit-learn 独立复算。', '',
        'MiniRocket 的多变量代码出自 Dempster、Schmidt 与 Webb 的项目。固定版本、数值依赖及数据校验见运行核验文件。' +
        f'[KDD 2021 论文](https://doi.org/10.1145/3447548.3467231) · [本次使用的作者代码](https://github.com/angus924/minirocket/blob/{COMMIT}/code/minirocket_multivariate.py)', '',
        '复现时先执行 `train.py`，再执行 `calibrate_run_mini.py`、`replay_models.py` 与 `score_and_plot.py`。Python 3.9 环境的附加依赖为 `numba==0.60.0` 和 `llvmlite==0.43.0`，可装入 `tmp/miniRocketDeps` 或当前环境。']
    (HERE / '实验报告.md').write_text('\n'.join(text) + '\n', encoding='utf8')
    dump(HERE / '运行核验.json', dict(upstream_commit=COMMIT, upstream_sha256=digest(HERE/'upstream/minirocket_multivariate.py'),
         dependencies={'numpy':'2.0.2','numba':'0.60.0','llvmlite':'0.43.0','scikit-learn':'1.6.1'},
         scripts={p.name:digest(p) for p in HERE.glob('*.py')},
         model_replay={ds:digest(HERE/f'{ds}_模型回放核验.json') for ds in SETS},
         input_wave_sha={ds:read(CACHE/f'{ds}_manifest.json')['waves_sha'] for ds in SETS},
         outer_runs=len(receipts), train_labels='outer sources only', independent_tools_per_dataset=3,
         receipts=receipts, real_file_seed_pairs=3*(2784+945), figure_files={p.name:digest(p) for p in FIGURES.iterdir() if p.is_file()}))
    print(table(summary), '\n', table(delta), flush=True)


if __name__ == '__main__':
    for dataset, cutters in SETS.items():
        replayed = read(HERE / f'{dataset}_模型回放核验.json')
        for cutter in cutters:
            rows = replayed[str(cutter)]
            assert [row['seed'] for row in rows] == list(SEEDS)
            assert all(row['all_transform_parameters_exact'] and row['max_margin_error'] < 2e-8 for row in rows)
    receipts = verify_artifacts()
    cases, by_tool, summary = score()
    extend_figures(cases, summary)
    report(summary, by_tool, receipts)
