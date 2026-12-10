"""Refit the authors' transform and replay saved linear models on blinded rows."""
import argparse

from train import CACHE, HERE, METHOD, SEEDS, SETS, byte_hash, digest, dump, numba, np, pd, read, rocket, seed_numba, waves
from threadpoolctl import threadpool_limits


def replay_dataset(dataset):
    wave = waves(dataset)
    index = pd.read_csv(CACHE / f'{dataset}_index.csv').sort_values('signal_row')
    results = {}
    for held in SETS[dataset]:
        summaries = []
        train = index.loc[index.tool.ne(held), 'signal_row'].to_numpy()
        target = index.loc[index.tool.eq(held), 'signal_row'].to_numpy()
        for seed in SEEDS:
            base = HERE / 'unified' / METHOD / dataset / f'held_{held}' / str(seed)
            raw = base / 'outer.npz'
            model = base / 'outer_model.npz'
            sign = read(raw.with_suffix('.json'))
            assert byte_hash(train) == sign['identity']['train_ids'] and digest(model) == sign['model_sha']
            np.random.seed(seed)
            seed_numba(seed)
            params = rocket.fit(wave[train])
            with np.load(model) as saved, np.load(raw) as pred:
                for i, key in enumerate(['num_channels', 'channel_indices', 'dilations', 'features_per_dilation', 'biases']):
                    np.testing.assert_array_equal(params[i], saved[key])
                slots = saved['alpha_slots']
                assert len(slots) == 1 and slots[0] == read(base/'source_lock.json')['selected_epoch']
                np.testing.assert_array_equal(pred['ids'], target)
                rows = np.linspace(0, len(target) - 1, 9, dtype=int)
                feat = rocket.transform(wave[target[rows]], params).astype(np.float64)
                values = ((feat - saved['source_center']) / saved['source_l2']) @ saved['coefficients'][0] + saved['intercept']
                expected = pred[f'score_{slots[0]}'][rows]
                np.testing.assert_allclose(values, expected, atol=2e-8, rtol=2e-8)
                np.testing.assert_array_equal(values.argmax(1), expected.argmax(1))
                summaries.append(dict(seed=seed, all_transform_parameters_exact=True,
                                      biases_sha256=byte_hash(params[-1]), replayed_target_rows=target[rows].tolist(),
                                      max_margin_error=float(np.abs(values-expected).max())))
        assert len({row['biases_sha256'] for row in summaries}) == len(SEEDS)
        results[str(held)] = summaries
    dump(HERE / f'{dataset}_模型回放核验.json', results)
    print(dataset, 'all nine fitted transforms reproduced; saved margins replayed', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', nargs='+', choices=list(SETS), default=list(SETS))
    args = p.parse_args()
    numba.set_num_threads(2)
    with threadpool_limits(limits=2, user_api='blas'):
        for ds in args.dataset:
            replay_dataset(ds)
