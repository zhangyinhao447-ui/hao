"""Fit the four M2 arms on PHM. Target wear, flute widths and cut indices are not model inputs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from prepare_phm import CACHE, HERE, WORK, TOOLS, sha, dump
sys.path.insert(0, str(WORK / "多机床铣削磨损_M1与M3_四组消融"))
from run import calibrate_rule
from inputs import four, wave_spectrum
import dimensioned_head as head

exp = four.exp
archive = exp.old.archive


def source_coordinates(src, waves):
    spectra = {}
    for donor, rows in src[src.stage_code == 2].groupby("tool", sort=True):
        ids = rows.sort_values("run").signal_row.to_numpy()
        data = waves[ids].astype(np.float64)
        centers = wave_spectrum.centers_from_real(data)
        side = np.stack([wave_spectrum.describe(w, centers)[0] for w in data])
        assert side.shape == (len(ids), wave_spectrum.SIDE_DIM) and np.isfinite(side).all()
        spectra[donor] = dict(rows=ids, side=side, centers=centers)
    return spectra


def banks_for(src, coords, held, spectra):
    native = src.copy()
    # The original bank divides its exposure coordinate by 60. The fit and derivative
    # here use cuts and micrometres/cut. This adapter does not impute contact times.
    native["cumulated_tool_contact_time"] = 60.0 * native.run
    # No per-cut path or feed channels were released. Constant placeholders cancel
    # under the original median/IQR scaling and give exactly two inactive controls.
    # A positive constant in column 2 keeps the original relative scale floor positive.
    disabled = np.broadcast_to([0.,1.], (len(src),2))
    banks, draws = four.fold_banks(dict(tr=np.arange(len(src)),source_y=src.stage_code.to_numpy(),
                                        source_x=coords),native,disabled,held)
    for bank, draw in zip(banks,draws):
        assert (bank.q == 0).all() and (draw["cond"][:,:2] == 0).all()
        np.testing.assert_allclose(bank.time / 60., bank.run)
    triples = [head.Triplets(b,spectra[b.tool]) for b in banks]
    return banks, draws, triples


def provenance():
    modules = (four, exp, archive, head, wave_spectrum, four.boundary, four.local, four.gen,
               sys.modules["run"], sys.modules["run_augmentation"], sys.modules["run_baselines"],
               sys.modules["calibrate"], sys.modules["pair_readout"], exp.old, four.gen.gan, archive.own,
               archive.base, four.spectral)
    files = [Path(__file__), CACHE/"inputs.json", *(Path(m.__file__) for m in modules)]
    return {p.relative_to(WORK).as_posix():sha(p) for p in files}


def fit(held):
    root = HERE/"results"/f"C{held}"
    root.mkdir(exist_ok=True, parents=True)
    sig = provenance()
    if all((root/f"seed_{s}.json").exists() and (root/f"seed_{s}.npz").exists() and
           (json.loads((root/f"seed_{s}.json").read_text(encoding="utf-8")).get("signature") == sig) and
           (json.loads((root/f"seed_{s}.json").read_text(encoding="utf-8"))["sha256"] == sha(root/f"seed_{s}.npz"))
           for s in four.SEEDS) and (root/"fold.json").is_file() and (root/"plan.npz").is_file():
        print(f"C{held} already verified", flush=True)
        return
    meta = pd.read_csv(CACHE/"cuts.csv",usecols=["signal_row","tool","run","wear","stage_code"])
    np.testing.assert_array_equal(meta.signal_row, np.arange(len(meta)))
    train = np.flatnonzero(meta.tool != held)
    test = np.flatnonzero(meta.tool == held)
    src = meta.iloc[train].reset_index(drop=True)
    del meta
    donors = sorted(int(d) for d in src.tool.unique())
    assert set(donors) == set(TOOLS)-{held} and (len(train),len(test)) == (630,315)
    assert not np.intersect1d(train,test).size
    mu, tensor, legacy, waves = (np.load(CACHE/(k+".npy"),mmap_mode="r") for k in
                                ("means","fluctuation","calibration_cepstrum","waves"))
    grid = []
    selection = archive.select_parameters(src,mu[train],legacy[train],held,donors,grid)
    pd.DataFrame(grid).to_csv(root/"source_parameter_grid.csv",index=False)
    main, aux = selection["mean_config"], selection["base_configs"][0]
    keys, rank = (tuple(main[1:3]),tuple(aux[1:3])), tuple(aux[3])
    cfg, weights, thresholds = calibrate_rule(src,mu[train],tensor[train],donors,keys,rank)
    dump(root/"calibration.json",dict(selected=selection,lock=cfg,weights=weights,thresholds=thresholds))
    print(f"C{held}: sources {donors}, rank={rank}, w={cfg['weight']}, band={cfg['band']}, quorum={cfg['quorum']}",flush=True)
    y, domains = src.stage_code.to_numpy(), src.tool.to_numpy()
    mapped = exp.tensors_for_fold(mu,tensor,train,test,y,domains,rank)
    x, v = mapped.baseline
    xx, vv, state, history, traces = exp.fit_shared(mapped,y,domains,keys,conditional=True)
    for r, expected, is_source in ((train,xx,True),(test,vv,False)):
        np.testing.assert_allclose(exp.encode_raw(tensor[r],mu[r],state,is_source),expected,rtol=2e-5,atol=1e-4)
    np.testing.assert_array_equal(x[:,:3],xx[:,:3])
    np.testing.assert_array_equal(v[:,:3],vv[:,:3])
    w = cfg["weight"]
    scores = exp.readout(x,v,y,keys)
    real = exp.fuse(scores,w)
    adapted = exp.fuse(exp.readout(xx,vv,y,keys),w)
    neighbors, _ = four.local.fractions(x,v,y,domains)
    side = four.measured_side(real,neighbors,cfg)
    side_adapted = four.measured_side(adapted,neighbors,cfg)
    p1, c1 = four.decision_pair(scores[0],four.measured_side(scores[0],neighbors,cfg))
    p2, c2 = four.decision_pair(real,side)
    spectra = source_coordinates(src,waves)
    base_banks = banks_for(src,x,held,spectra)
    full_banks = banks_for(src,xx,held,spectra)
    plan = {}
    for k in ("left","right","donor","interval_id","time","wear","time_fraction","wear_fraction","cond"):
        val = np.concatenate([d[k] for d in base_banks[1]])
        np.testing.assert_array_equal(val,np.concatenate([d[k] for d in full_banks[1]]))
        if k == "time":
            plan["cut_position"] = val/60.
        else:
            plan[k] = val
    for key in ("left","right"):
        ids = plan[key]
        assert np.isin(ids,train).all()
        located = src.set_index("signal_row").loc[ids]
        np.testing.assert_array_equal(located.tool,plan["donor"])
        assert (located.stage_code == 2).all()
    assert len(plan["left"]) == (int((y==2).sum())+1)//2
    np.testing.assert_array_equal(np.vstack([d["wear_x"] for d in base_banks[1]])[:,:3],
                                  np.vstack([d["wear_x"] for d in full_banks[1]])[:,:3])
    np.savez_compressed(root/"plan.npz",tr=train,te=test,**plan)
    donor_logs = []
    for b, d in zip(base_banks[0],base_banks[1]):
        info = dict(b.details)
        info["origin_cut"] = info.pop("t_origin_seconds")/60.
        info["n_generated"] = len(d["donor"])
        info["spectrum_bins"] = spectra[b.tool]["centers"].tolist()
        donor_logs.append(info)
    dump(root/"fold.json", dict(held=held,sources=donors,n_train=len(train),n_test=len(test),
         source_class_counts=np.bincount(y,minlength=3).tolist(),exposure_unit="cut", inactive_condition_columns=[0,1],
         rank=rank,keys=keys,lock=cfg,donors=donor_logs,transfer_history=history,pseudo=traces,signature=sig))
    for seed in four.SEEDS:
        dest = root/f"seed_{seed}.npz"
        arrays = dict(tr=train,te=test,mean_plain=p1,mean_common=c1,tucker_plain=p2,tucker_common=c2)
        logs = {}
        for name, a,b,banks, guard in (("generated",x,v,base_banks,side),("full",xx,vv,full_banks,side_adapted)):
            orig, core, spectrum, steps, logs[name] = head.train_source_generation(a,y,keys,*banks,seed)
            margins,_ = four.augmented_scores(a,b,y,keys,w,orig,core)
            plain,common = four.decision_pair(four.votes(margins),guard)
            for key,value in (("plain",plain),("common",common),("anchor",orig),("core",core),
                              ("spectrum",spectrum),("accepted_step",steps)):
                arrays[f"{name}_{key}"] = value
        np.savez_compressed(dest,**arrays)
        dump(dest.with_suffix(".json"),dict(seed=seed,held=held,sha256=sha(dest),signature=sig,training=logs))
        print(f"C{held} seed {seed}: four arms, {len(plan['donor'])} late examples per augmented arm",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("held",nargs="+",type=int,choices=TOOLS)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        for held in args.held:
            fit(held)
