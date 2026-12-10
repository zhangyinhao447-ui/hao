"""Use PHM's source selection, cut-based wear interpolation and fixed condition schema on M2."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from primary import ROOT, incumbent, digest, write_json

prior = incumbent.prior
four = prior.four
exp = incumbent.exp
PACK = exp.old.PACKED


def split(held):
    file = PACK / 'per_tool_wear_stage_labels.csv'
    index = pd.read_csv(file, usecols=['tool','signal_row']).sort_values('signal_row')
    np.testing.assert_array_equal(index.signal_row, np.arange(len(index)))
    test = np.flatnonzero(index.tool.to_numpy() == held)
    table = pd.read_csv(file, skiprows=(1 + test).tolist(),
                        usecols=['tool','signal_row','stage_code','wear','run'])
    np.testing.assert_array_equal(table.signal_row, np.flatnonzero(index.tool != held))
    assert held not in set(table.tool) and (len(table),len(test)) == (1856,928)
    return table, test


def spectra_for(src):
    # Filenames and slice offsets are used only to load real source waveforms.
    raw = pd.read_csv(PACK / 'per_tool_wear_stage_labels.csv',
        usecols=['signal_row','file','sha256','start_sample','stop_sample_exclusive']).set_index('signal_row')
    spectra = {}
    for donor, rows in src[src.stage_code == 2].groupby('tool',sort=True):
        ids = rows.sort_values('run').signal_row.to_numpy()
        waves = np.stack([prior.wave_spectrum.read_wave(r).astype(np.float32)
                          for r in raw.loc[ids].itertuples()]).astype(float)
        centers = prior.wave_spectrum.centers_from_real(waves)
        side = np.stack([prior.wave_spectrum.describe(w,centers)[0] for w in waves])
        spectra[donor] = dict(rows=ids, centers=centers, side=side)
    return spectra


def train(held):
    dest = ROOT / 'strict_source' / f'T{held}'
    dest.mkdir(parents=True, exist_ok=True)
    table, te = split(held)
    tr = table.signal_row.to_numpy()
    tools = sorted(map(int,table.tool.unique()))
    y, dom = table.stage_code.to_numpy(), table.tool.to_numpy()
    mu = np.load(PACK / 'force_means.npy')
    texture = np.load(exp.old.FLUCTUATION, mmap_mode='r')
    cep = np.load(PACK / 'cepstrum.npy', mmap_mode='r')
    grid = []
    selected = prior.archive.select_parameters(table, mu[tr], cep[tr], held, tools, grid)
    pd.DataFrame(grid).to_csv(dest / 'source_parameter_grid.csv',index=False)
    main, aux = selected['mean_config'], selected['base_configs'][0]
    keys, rank = (tuple(main[1:3]),tuple(aux[1:3])),tuple(aux[3])
    cfg, weights, thresholds = prior.calibrate_rule(table,mu[tr],texture[tr],tools,keys,rank)
    write_json(dest/'selection.json', dict(keys=keys, rank=rank, cfg=cfg, selection=selected, weights=weights, thresholds=thresholds))
    x, v = exp.tensors_for_fold(mu,texture,tr,te,y,dom,rank).baseline
    scores = exp.readout(x,v,y,keys)
    neighbors = four.local.fractions(x,v,y,dom)[0]
    fused = exp.fuse(scores,cfg['weight'])
    side = four.measured_side(fused,neighbors,cfg)
    result = dict(test=te, mean=four.decision_pair(scores[0],four.measured_side(scores[0],neighbors,cfg))[1],
                  tucker=four.decision_pair(fused,side)[1])
    spectra=spectra_for(table)
    for tool, values in spectra.items():
        np.savez_compressed(dest/f'spectrum_T{tool}.npz', **values)
    banks=prior.banks_for(table,x,held,spectra)
    plan={k:np.concatenate([d[k] for d in banks[1]]) for k in ('left','right','donor','time','wear','cond','wear_fraction','time_fraction')}
    assert len(plan['donor']) == {4:186,5:205,6:195}[held]
    for k in ('left','right'):
        assert np.isin(plan[k],tr[y==2]).all()
    np.savez_compressed(dest/'plan.npz',tr=tr,test=te,**plan)
    for seed in four.SEEDS:
        anchor,core,spectrum,step,log=prior.head.train_source_generation(x,y,keys,*banks,seed)
        margins=four.augmented_scores(x,v,y,keys,cfg['weight'],anchor,core)[0]
        result[f'generated_{seed}']=four.decision_pair(four.votes(margins),side)[1]
        np.savez_compressed(dest/f'features_{seed}.npz',anchor=anchor,core=core,spectrum=spectrum,step=step)
        write_json(dest/f'training_{seed}.json',log)
        print('Source-only strict PHM protocol',held,seed,len(core),flush=True)
    np.savez_compressed(dest/'predictions.npz',**result)
    write_json(dest/'verified.json',dict(keys=keys,rank=rank,source_tools=tools,rows=tr,exposure='cut',
        inactive_controls=[0,1],prediction_sha256=digest(dest/'predictions.npz'),script=digest(Path(__file__))))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('held',type=int,choices=[4,5,6])
    held=p.parse_args().held
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        train(held)
