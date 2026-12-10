"""Run matched comparisons F (interpolation), G (GAN structure), H (monotonic loss), in order."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import shared_transfer as exp
from shared_transfer import old, OUT
import late_generation as gen


def verified(path):
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert path.is_file() and old.base.digest(path) == info["sha256"], path
    return info


def fold_banks(z, meta, process, held):
    idx, y, x = z["tr"], z["source_y"], z["source_x"]
    src = meta.iloc[idx]
    donors = sorted(set(src.tool))
    assert held not in donors and len(donors) == 2
    banks = []
    for tool in donors:
        loc = np.flatnonzero((src.tool.to_numpy() == tool) & (y == 2))
        loc = loc[np.argsort(src.run.to_numpy()[loc])]
        banks.append(gen.LateBank(x[loc],src.iloc[loc],process[idx[loc]]))
    n = np.array([len(b.x) for b in banks])
    total = int(np.ceil(n.sum()/2))
    quota = n/n.sum()*total
    allocation = np.floor(quota).astype(int)
    for i in np.argsort(-(quota-allocation),kind="stable")[:total-allocation.sum()]:
        allocation[i] += 1
    draws = [b.draw(int(m),np.random.default_rng(51907+held*97+b.tool)) for b,m in zip(banks,allocation)]
    assert sum(len(d["left"]) for d in draws) == total
    return banks, draws


def run_stage(stage, held, meta, process, signature):
    basepath = OUT/f"baseline_T{held}.npz"
    info = verified(basepath)
    fp = OUT/f"F_T{held}.npz"
    base_sig = info["sha256"]
    deps = dict(mapping=base_sig, code=signature)
    if stage != "F":
        deps["F"] = verified(fp)["sha256"]
    if stage == "H":
        deps["G"] = verified(OUT/f"G_T{held}.npz")["sha256"]
    path = OUT/f"{stage}_T{held}.npz"
    if path.exists() and path.with_suffix(".json").exists() and verified(path)["dependencies"] == deps:
        print(f"{stage} T{held} verified",flush=True)
        return
    with np.load(basepath) as z:
        sx,v,y,w = z["source_x"],z["target_x"],z["source_y"],float(z["w"])
        banks,draws = fold_banks(z,meta,process,held)
    keys = tuple(tuple(k) for k in info["keys"])
    plan = {k:np.concatenate([d[k] for d in draws]) for k in draws[0]}
    fake_y = np.full(len(plan["time"]),2,dtype=int)
    yy = np.r_[y,fake_y]
    values, logs = {}, {}

    def evaluate(name, fake):
        assert fake.shape == (len(fake_y),sx.shape[1])
        scores = exp.readout(np.row_stack((sx,fake)),v,yy,keys)
        values["scores_"+name] = scores
        values["pred_"+name] = exp.fuse(scores,w).argmax(1)
        values["samples_"+name] = fake

    if stage == "F":
        values.update(plan)
        for name in ("time","wear"):
            evaluate(name,plan[name+"_x"])
            logs[name] = [dict(tool=b.tool, **b.order_stats(d[name+"_x"], d["cond"])) for b,d in zip(banks,draws)]
    else:
        with np.load(fp) as cached:
            for n,a in plan.items():
                np.testing.assert_array_equal(cached[n],a)
        arms = (("single",False,0.),("two",True,0.)) if stage=="G" else (("mono",True,.5),)
        for seed in gen.SEEDS:
            for name,serial,mono in arms:
                fake, local_log = [], []
                for bank,draw in zip(banks,draws):
                    f,l = gen.generate(bank,draw,seed,serial,mono)
                    fake.append(f)
                    local_log.append(dict(tool=bank.tool,**l))
                key = f"{name}_{seed}"
                evaluate(key,np.vstack(fake))
                logs[key] = local_log
            print(f"{stage} T{held} finished seed {seed}",flush=True)
    old.save_arrays(path,values)
    old.write_json(path.with_suffix(".json"),dict(sha256=old.base.digest(path),dependencies=deps,
                   sources=[b.details for b in banks],fake_counts=np.bincount(fake_y,minlength=3).tolist(),logs=logs))
    print(f"{stage} T{held} complete ({len(fake_y)} late samples)",flush=True)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    process = np.load(old.HERE/"process_conditions.npy")
    sig = {p.name:old.base.digest(p) for p in (Path(__file__),Path(gen.__file__),Path(exp.__file__),
           Path(gen.gan.__file__), old.WORK/"多机床铣削磨损_M1"/"m1_paired_residual_gan.py")}
    protocol_hash = old.base.digest(OUT/"protocol.json")
    for held in (4,5,6):
        assert verified(OUT/f"baseline_T{held}.npz")["protocol"] == protocol_hash
    for stage in ("F","G","H"):
        for held in (4,5,6):
            run_stage(stage,held,meta,process,sig)
        print(f"{stage} complete for all three tools",flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
