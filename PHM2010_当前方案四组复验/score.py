"""Score frozen predictions against the three optical measurement files in PHM10_train.zip."""
import json
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from replay import CURRENT, OUT, PREPARED, SEEDS, STEPS, sha, save

sys.path.insert(0, str(CURRENT))
from verify_primary import DATA, optical


ARMS = ['A_仅三均值', 'B_加源刀Tucker', 'C_加晚期增强', 'D_当前完整方案']
CHECKS = ['原共享迁移', '同流程仅实测', '同校准中央窗', '进退刀与时长校准']
MEASURES = ['准确率', 'Macro-F1', '早期召回', '中期召回', '晚期召回']


def get_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def csv(table, name):
    table.to_csv(OUT / name, index=False, float_format='%.9f', encoding='utf-8-sig')


def score():
    inputs = get_json(PREPARED / 'inputs.json')
    assert sha(PREPARED / 'cuts.csv') == inputs['outputs']['cuts.csv']
    index = pd.read_csv(PREPARED / 'cuts.csv')
    rows, fold_scores, audit = [], [], {}
    with zipfile.ZipFile(DATA / inputs['archive']) as archive:
        for t in (1, 4, 6):
            y, optical_record = optical(archive, t)
            assert optical_record['crc32'] == inputs['label_crc32'][str(t)]
            src = index[index.tool != t]
            cuts = index[index.tool == t].sort_values('run')
            assert len(src) == 630 and len(cuts) == 315 and set(src.sha256).isdisjoint(cuts.sha256)
            np.testing.assert_array_equal(cuts.stage_code, y)
            generated = get_json(OUT / 'generation_replay' / f'C{t}.json')
            assert not generated['read_target_labels']
            early = OUT / 'results' / f'C{t}'
            final = OUT / 'confirmation' / f'C{t}'
            paths = {name: OUT / name / f'C{t}' for name in STEPS}
            assert get_json(early / 'replay.json')['predictions_and_generator_outputs_identical']
            for path in paths.values():
                receipt = get_json(path / 'receipt.json')
                assert get_json(path / 'replay.json')['model'] == sha(path / 'receipt.json')
                assert all(sha(path / k) == h for k, h in receipt['outputs'].items())
                lock = get_json(path / 'lock.json')
                assert set(lock['source_rows']) == set(src.signal_row) and set(lock['source_tools']) == set(src.tool)
            with np.load(early / 'plan.npz') as plan:
                for k in ('left', 'right'):
                    assert np.isin(plan[k], src.loc[src.stage_code == 2, 'signal_row']).all()
                added = len(plan['donor'])
                assert added == (sum(src.stage_code == 2) + 1) // 2
            # Fixed-cut labels used in two of the published classification methods.
            fixed = np.searchsorted([50, 175], cuts.run.to_numpy(), side='left')
            audit[f'C{t}'] = dict(optical=optical_record, real_source=len(src), real_target=len(y),
                generated_late=added, labels_different_from_fixed_50_175=int(np.sum(y != fixed)))
            with np.load(final / 'predictions.npz') as last, np.load(paths['ordering'] / 'predictions.npz') as central, np.load(paths['duration'] / 'predictions.npz') as duration:
                for pack in (last, central, duration):
                    np.testing.assert_array_equal(pack['test'], cuts.signal_row)
                for seed in SEEDS:
                    assert generated['checks'][str(seed)]['regenerated_late'] == added
                    file = early / f'seed_{seed}.npz'
                    assert sha(file) == get_json(file.with_suffix('.json'))['sha256']
                    with np.load(file) as pack:
                        np.testing.assert_array_equal(pack['te'], cuts.signal_row)
                        np.testing.assert_array_equal(pack['tr'], src.signal_row)
                        predictions = dict(zip(ARMS + CHECKS, [pack['mean_common'], pack['tucker_common'],
                            pack['generated_common'], last[f'confirmed_primary_{seed}'], pack['full_common'],
                            last['confirmed_primary_real'], central[f'ordered_central_{seed}'], duration[f'extended_geometry_select_{seed}']]))
                    table = pd.DataFrame({'刀具': f'C{t}', '切次': cuts.run.to_numpy(), '种子': seed, '实测阶段': y,
                        '源文件': cuts.file.to_numpy(), **predictions})
                    rows.append(table)
                    for arm, pred in predictions.items():
                        assert len(pred) == 315 and np.isin(pred, [0, 1, 2]).all()
                        cm = confusion_matrix(y, pred, labels=[0, 1, 2])
                        correct = int(np.trace(cm))
                        measures = [100 * correct / len(y), 100 * f1_score(y, pred, labels=[0, 1, 2], average='macro'),
                                    *(100 * cm.diagonal() / cm.sum(1))]
                        fold_scores.append({'组别': arm, '刀具': f'C{t}', '种子': seed, '判对': correct,
                            '切次总数': len(y), **dict(zip(MEASURES, measures))})
    cuts = pd.concat(rows, ignore_index=True)
    assert len(cuts) == 2835 and len(cuts.drop_duplicates(['刀具', '切次'])) == 945
    assert not cuts.duplicated(['刀具', '切次', '种子']).any()
    fold_scores = pd.DataFrame(fold_scores)
    by_tool = fold_scores.groupby(['组别', '刀具'], sort=False, as_index=False)[MEASURES].mean()
    combined = by_tool.groupby('组别', sort=False, as_index=False)[MEASURES].mean()
    seed_scores = fold_scores.groupby(['组别', '种子'], sort=False)['准确率'].mean().unstack(0)
    for arm in ARMS + CHECKS:
        np.testing.assert_allclose(combined.loc[combined['组别'] == arm, '准确率'].item(), 100 * (cuts[arm] == cuts['实测阶段']).mean())
    audit['同流程仅实测与完整方案预测不同次数'] = int((cuts[ARMS[-1]] != cuts[CHECKS[1]]).sum())
    audit['增加晚期增强的三刀平均准确率变化_百分点'] = {str(s): float(v) for s, v in (seed_scores[ARMS[2]] - seed_scores[ARMS[1]]).items()}
    audit['真值与固定50及175切次边界的差异数'] = sum(audit[k]['labels_different_from_fixed_50_175'] for k in ('C1', 'C4', 'C6'))
    csv(fold_scores, '逐刀逐种子.csv')
    csv(cuts, '逐切次预测.csv')
    csv(by_tool, '逐刀结果.csv')
    csv(combined, '四组消融与配对对照.csv')
    save(OUT / '原始磨损与实验复核.json', audit)
    print(combined.to_string(index=False, float_format='%.3f'))
    print(by_tool[by_tool['组别'].isin(ARMS)].pivot(index='组别', columns='刀具', values='准确率').to_string(float_format='%.3f'))
    print('Fixed vs optical disagreement per tool:', [audit[k]['labels_different_from_fixed_50_175'] for k in ('C1','C4','C6')])
    print('Delta by seed:', audit['增加晚期增强的三刀平均准确率变化_百分点'])
    print('Differences from full arm real-only:', audit['同流程仅实测与完整方案预测不同次数'])


if __name__ == '__main__':
    score()
