"""Supplementary inference intervention: supply the same original force to the main SVM and the new core."""
import numpy as np
import pandas as pd
import torch

from run_conditioned import OUT, conditional, old, read


def replay(held):
    meta = pd.read_csv(old.PACKED/"per_tool_wear_stage_labels.csv")
    q = np.load(old.HERE/"process_conditions.npy")
    spec = read(old.archive.OUT/"selected.json")[str(held)]
    keys = tuple(tuple(c[1:3]) for c in (spec["mean_config"],spec["base_configs"][0]))
    outputs, checks = {}, []
    with np.load(OUT/f"T{held}.npz") as data, np.load(old.OUT/f"T{held}_wear66.npz") as archived:
        tr, te = data["tr"], data["te"]
        x, target, _ = old.project(meta,tr,te,spec,"wear66",q)
        fit = meta.iloc[tr].reset_index(drop=True)
        wear,_ = old.gan.wear_coordinates(fit)
        bank = old.gan.SourceBank(x,fit,q[tr],wear)
        refs,left,right = np.searchsorted(tr,data["ids"]).T
        np.testing.assert_array_equal(tr[np.column_stack((refs,left,right))],data["ids"])
        draw = old.gan.Draw(refs,left,right,data["fraction"])
        anchor,_,limit,direction,fraction,_ = conditional.batch(bank,draw)
        perm = conditional.exchange_within_stage(data["fake_y"])
        y = np.r_[bank.y,data["fake_y"]]
        weights = np.r_[np.ones(len(tr)),archived["fake_weights_natural"]]
        offset = archived["shift_natural"][y]
        for seed in old.SEEDS:
            new = data[f"x_new_two_{seed}"]
            original = data[f"x_two_{seed}"]
            cut = torch.as_tensor(data[f"x_cut_{seed}"][:,3:],dtype=anchor.dtype)

            def core(force, exchange=False):
                u = (torch.as_tensor(force,dtype=anchor.dtype)-anchor[:,:3])/limit[:,:3]
                shift = conditional.core_step(u[perm] if exchange else u,direction,fraction)
                return (cut+conditional.CORE_LINK_SHARE*limit[:,3:]*shift).numpy()

            reconstructed = core(new[:,:3])
            error = float(np.abs(reconstructed-new[:,3:]).max())
            np.testing.assert_allclose(reconstructed,new[:,3:],rtol=1e-6,atol=2e-6)
            coupled = core(original[:,:3])
            swapped = core(original[:,:3],exchange=True)
            checks.append(dict(tool=held,seed=seed,reconstruction_error=error,
                               exchanged_core_rms=conditional.rms(coupled-swapped),
                               cut_core_rms=conditional.rms(coupled-cut.numpy())))
            for arm,c in (("aligned",coupled),("swapped",swapped),("cut",cut.numpy())):
                fake = np.column_stack((original[:,:3],c))
                scores = old.score_heads(np.vstack((x,fake))+offset,target,y,weights,keys)
                np.testing.assert_array_equal(scores[0], data[f"s_natural_uda_two_{seed}"][0])
                outputs[f"x_{arm}_{seed}"] = fake
                outputs[f"s_{arm}_{seed}"] = scores
    old.save_arrays(OUT/f"T{held}_fixed_force.npz",outputs)
    return checks
