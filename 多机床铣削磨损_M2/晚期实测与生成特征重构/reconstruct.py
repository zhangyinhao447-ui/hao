"""Construct one signal consistent with an archived GAN feature vector, for visualization."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
TRANSFER = M2 / "阶段约束张量迁移_八轮实验"
FITS = M2 / "T5早中期误判_仅晚期校正" / "results"
sys.path.insert(0, str(TRANSFER))
import shared_transfer as shared
from m1_paired_residual_data import prep, Q_FLOORS

N = prep.LENGTH
FS = prep.FS
PHASE_SEED = 1701
GAN_SEED = 42
HELD = 5
FREQ_MAX = 6000
DISPLAY_MS = 45


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_archive(path):
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    assert sha256(path) == info["sha256"], path
    return info


def select_pair(meta, plan, tr):
    late = meta[(meta.tool == HELD) & (meta.stage_code == 2)].sort_values("run")
    ref = late.iloc[len(late) // 2]
    process = np.load(M2 / "全量源刀早晚期生成" / "process_conditions.npy")
    q_ref = process[int(ref.signal_row)]
    distance = np.empty(len(plan["donor"]))
    for donor in np.unique(plan["donor"]):
        source_rows = tr[(meta.tool.to_numpy()[tr] == donor) & (meta.stage_code.to_numpy()[tr] == 2)]
        q = process[source_rows]
        center = np.median(q, axis=0)
        floors = [Q_FLOORS[0], Q_FLOORS[1] * center[1]]
        scale = np.maximum(np.quantile(q, .75, axis=0) - np.quantile(q, .25, axis=0), floors)
        ids = np.flatnonzero(plan["donor"] == donor)
        alpha = plan["time_fraction"][ids, None]
        physical = (1-alpha)*process[plan["left"][ids]] + alpha*process[plan["right"][ids]]
        np.testing.assert_allclose((physical-center)/scale, plan["cond"][ids, :2], atol=1e-9)
        distance[ids] = np.linalg.norm((physical - q_ref) / scale, axis=1)
    eligible = np.flatnonzero(distance <= 1.5)
    if not len(eligible):
        raise ValueError("No eligible synthesis with the original condition tolerance.")
    # Reference by cutting order; among eligible samples rank only on conditioning, never signal similarity.
    wear_diff = abs(plan["wear"][eligible] - ref.wear)
    order = np.lexsort((eligible, distance[eligible], wear_diff))
    k = int(eligible[order[0]])
    return ref, k, float(distance[k]), int(len(eligible))


def descriptors(wave):
    """Canonical NumPy cepstrum, local RMS and local mean as in the original M2 encoder."""
    mean = wave.mean(axis=1)
    residual = wave - mean[:, None]
    short = np.lib.stride_tricks.sliding_window_view(residual, prep.N_SHORT, axis=-1)[:, ::prep.STEP]
    cep = np.concatenate((prep.cepstral_rows(short), prep.cepstral_rows(residual)[:, None]), axis=1)
    local_mean = np.column_stack((short.mean(axis=-1), np.zeros(3)))
    return np.concatenate((cep.swapaxes(1, 2), local_mean[:, None]), axis=1), mean


def source_bases(state):
    # Forward source factors use U^T M. The orthonormal truncated inverse uses M^T U.
    return [state[f"M{k}"].astype(float).T @ state[f"U{k}"].astype(float) for k in (1, 2, 3)]


def projection_inverse(features, state, bases, *, source=True):
    core = (features[3:] * state["core_scale"] + state["core_center"]).reshape(3, 10, 1)
    projection = np.einsum("abc,ia,jb,kc->ijk", core, *bases, optimize=True)
    desc = projection*state["channel_scale"][:, None, None] + state["tensor_center"]
    desc[:, -1] /= state["relative_scale"][:, None]
    mean = features[:3]*state["mean_scale"] + state["mean_center"]
    reprojected = shared.encode_raw(desc[None], mean[None], state, source=source)[0]
    np.testing.assert_allclose(reprojected, features, atol=3e-5, rtol=3e-5)
    return desc, mean


def initial_spectrum(desc):
    # The full-window log-RMS sets the scale; its 64 retained real cepstral coefficients
    # give the shape of the smoothed log-power spectrum, with no observed phase.
    cepstrum = np.zeros((3, N))
    cepstrum[:, 1:65] = desc[:, 1:65, -1]
    cepstrum[:, -64:] = desc[:, 1:65, -1][:, ::-1]
    log_amplitude = np.fft.rfft(cepstrum).real * .5
    amplitude = np.exp(log_amplitude-log_amplitude.max(axis=1, keepdims=True))
    phase = np.random.default_rng(PHASE_SEED).uniform(-np.pi, np.pi, amplitude.shape)
    spectrum = amplitude * np.exp(1j * phase)
    spectrum[:, 0] = 0
    spectrum[:, -1] = amplitude[:, -1] * np.where(np.cos(phase[:, -1]) >= 0, 1., -1.)
    residual = np.fft.irfft(spectrum, n=N)
    scale = np.exp(desc[:, 0, -1]) / np.sqrt((residual**2).mean(axis=1))
    return spectrum*scale[:, None]


def torch_cepstrum(waves, hann):
    rms = waves.square().mean(dim=-1).clamp_min(1e-16).sqrt().log()
    dc_free = waves-waves.mean(dim=-1, keepdim=True)
    power = torch.fft.rfft(dc_free*hann).abs().square()
    floor = (power.mean(dim=-1, keepdim=True)*1e-8).clamp_min(1e-12)
    cep = torch.fft.irfft(torch.maximum(power, floor).log(), n=waves.shape[-1])[..., 1:65]
    return torch.cat((rms.unsqueeze(-1), cep), dim=-1)


def standardized_core(residual, state, bases, windows):
    residual = residual - residual.mean(dim=1, keepdim=True)
    short = residual.unfold(-1, prep.N_SHORT, prep.STEP)
    cep = torch.cat((torch_cepstrum(short, windows[0]),
                     torch_cepstrum(residual, windows[1])[:, None]), dim=1)
    loc = torch.cat((short.mean(dim=-1), residual.new_zeros((3, 1))), dim=1)
    desc = torch.cat((cep.transpose(1, 2), (loc*state["relative_scale"][:, None])[:, None]), dim=1)
    z = (desc-state["tensor_center"])/state["channel_scale"][:, None, None]
    # Fixed common tensor coordinates, with the original source-domain mapping.
    latent = torch.einsum("ijk,ia,jb,kc->abc", z, *bases).reshape(-1)
    return (latent-state["core_center"])/state["core_scale"]


def reconstruct(features, state, *, source=True, magnitude_prior=None, waveform_prior=None, line_bins=None):
    bases = source_bases(state) if source else [state[f"U{k}"].astype(float) for k in (1, 2, 3)]
    desc, mean = projection_inverse(features, state, bases, source=source)
    initial = initial_spectrum(desc)
    if waveform_prior is not None:
        if magnitude_prior is not None:
            raise ValueError("Use one prior per reconstruction.")
        wave = np.asarray(waveform_prior, dtype=float)
        if wave.shape != (3, N) or not np.isfinite(wave).all():
            raise ValueError("Expected a finite three-channel waveform prior.")
        initial = np.fft.rfft(wave-wave.mean(axis=1, keepdims=True))
        initial[:, 0] = 0
    if magnitude_prior is not None:
        magnitude = np.asarray(magnitude_prior, dtype=float).copy()
        if magnitude.shape != initial.shape or np.any(magnitude < 0) or not np.isfinite(magnitude).all():
            raise ValueError("Expected three finite, nonnegative one-sided magnitude spectra.")
        magnitude[:, 0] = 0
        alternate = magnitude*np.exp(1j*np.angle(initial))
        alternate[:, -1] = magnitude[:, -1]*np.sign(initial[:, -1].real)
        original_rms = np.linalg.norm(np.fft.irfft(initial, n=N), axis=1)
        alternate_rms = np.linalg.norm(np.fft.irfft(alternate, n=N), axis=1)
        if np.any(alternate_rms == 0):
            raise ValueError("A magnitude prior must have positive non-DC energy on every axis.")
        initial = alternate*(original_rms/alternate_rms)[:, None]
    spectrum = torch.from_numpy(initial)
    double = lambda array: torch.as_tensor(array, dtype=torch.float64)
    tstate = {k: double(v) for k, v in state.items()}
    tbases = [double(v) for v in bases]
    windows = [double(np.hanning(n)) for n in (prep.N_SHORT, N)]
    goal = double(features[3:])
    knots = torch.zeros((1, 3, 257), dtype=torch.float64, requires_grad=True)
    gain_mask = None
    if line_bins is not None:
        bins = np.asarray(line_bins, dtype=float)
        if waveform_prior is None or bins.ndim != 1 or not np.isfinite(bins).all() or np.any((bins < 0) | (bins > N/2)):
            raise ValueError("Expected valid line frequencies in FFT bins for a waveform prior.")
        grid = np.arange(N//2+1)
        protected = (np.abs(grid[:, None]-bins[None, :]) <= 3.5).any(axis=1)
        gain_mask = double(~protected)

    def signal():
        smooth = F.interpolate(knots, size=spectrum.shape[-1], mode="linear", align_corners=True)[0]
        gain = (smooth / 4).tanh()*4
        if gain_mask is not None:
            gain = gain * gain_mask
        return torch.fft.irfft(spectrum * gain.exp(), n=N)

    def core():
        return standardized_core(signal(), tstate, tbases, windows)

    def closure():
        opt.zero_grad()
        err = (core() - goal).square().mean()
        curvature = knots[..., 2:]-2*knots[..., 1:-1]+knots[..., :-2]
        loss = err + 2e-5*knots.square().mean() + 2e-4*curvature.square().mean()
        loss.backward()
        return loss

    initial_error = float((core()-goal).square().mean().sqrt().detach())
    opt = torch.optim.LBFGS([knots], lr=.8, max_iter=300, tolerance_grad=1e-9,
                            tolerance_change=1e-12, history_size=30, line_search_fn="strong_wolfe")
    opt.step(closure)
    with torch.no_grad():
        wave = signal().numpy() + mean[:, None]
        torch_result = core().numpy()
    # Independent check via the original NumPy feature code, not the optimization loss.
    final_desc, rec_mean = descriptors(wave)
    encoded = shared.encode_raw(final_desc[None], rec_mean[None], state, source=source)[0]
    np.testing.assert_allclose(torch_result, encoded[3:], atol=1e-6, rtol=2e-6)
    np.testing.assert_allclose(rec_mean, mean, atol=1e-9, rtol=0)
    return wave, encoded, initial_error


def load_reference(ref, state, target_coordinate):
    raw_path = prep.DATA / ref.file
    assert sha256(raw_path) == ref.sha256
    raw = raw_path.read_bytes()
    cut = slice(int(ref.start_sample), int(ref.stop_sample_exclusive))
    times = prep.published_vector(raw, "time_sensor")[cut]
    # Match the data type used by the archived M2 preprocessing when verifying its features.
    wave = np.stack([prep.published_vector(raw, "force_sensor_"+axis)[cut] for axis in "xyz"])
    assert len(times) == N and 0 < np.diff(times).min()
    fs_measured = (N-1)/(times[-1]-times[0])
    assert abs(fs_measured/FS-1) < .001
    tensor, mean = descriptors(wave.astype("float32").astype(float))
    actual = shared.encode_raw(tensor.astype("float32")[None], mean.astype("float32")[None], state, source=False)[0]
    np.testing.assert_allclose(actual, target_coordinate, atol=1e-4, rtol=1e-4)
    return times-times[0], wave, float(fs_measured)


def amplitude_spectrum(wave):
    hann = np.hanning(N)
    transformed = np.fft.rfft((wave-wave.mean(axis=1, keepdims=True))*hann)
    amp = abs(transformed)/hann.sum()
    amp[:, 1:-1] *= 2
    return amp


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base = TRANSFER / "results" / f"baseline_T{HELD}.npz"
    planpath = TRANSFER / "results" / f"F_T{HELD}.npz"
    fullpath = TRANSFER / "results" / f"H_T{HELD}.npz"
    fitpath = FITS / f"fit_T{HELD}_s{GAN_SEED}.npz"
    archives = {}
    for name, path in (("E", base), ("F", planpath), ("H", fullpath), ("current", fitpath)):
        archives[name] = verified_archive(path)["sha256"]
    deps = json.loads(fitpath.with_suffix(".json").read_text(encoding="utf8"))["dependencies"]["archives"]
    assert all(deps[name] == archives[name] for name in ("E", "F", "H"))
    with np.load(base) as b, np.load(planpath) as p, np.load(fitpath) as g, np.load(fullpath) as h:
        state = {k: b[k] for k in ("relative_scale", "tensor_center", "channel_scale", "mean_center",
                 "mean_scale", "core_center", "core_scale", "M1", "U1", "M2", "U2", "M3", "U3")}
        tr, te = b["tr"], b["te"]
        target_coordinates = b["target_x"]
        plan = {k: p[k] for k in ("donor", "left", "right", "time_fraction", "cond", "wear")}
        generated = g["features_mono"]
        np.testing.assert_array_equal(generated, h[f"samples_mono_{GAN_SEED}"])
        assert generated.shape == (len(plan["donor"]), 33)

    meta = pd.read_csv(M2 / "one_slice_per_run" / "per_tool_wear_stage_labels.csv")
    ref, idx, qdist, candidates = select_pair(meta, plan, tr)
    left, right = int(plan["left"][idx]), int(plan["right"][idx])
    assert left in tr and right in tr and int(ref.signal_row) in te
    assert all((meta.iloc[[left, right]].stage_code == 2) & (meta.iloc[[left, right]].tool == plan["donor"][idx]))
    # The reference waveform is first opened AFTER feature inversion.
    generated_wave, rec_feature, init_rmse = reconstruct(generated[idx], state)
    target_row = np.flatnonzero(te == int(ref.signal_row)).item()
    real_time, measured_wave, observed_fs = load_reference(ref, state, target_coordinates[target_row])
    err = rec_feature[3:]-generated[idx, 3:]
    time = np.arange(N)/FS
    max_jitter = float(abs(real_time-time).max())
    assert max_jitter < .25/FS
    frequencies = np.fft.rfftfreq(N, 1/FS)
    time_n = round(DISPLAY_MS * FS/1000) + 1
    start = (N-time_n)//2
    audit = dict(held_tool=HELD, generated_donor=int(plan["donor"][idx]), gan_seed=GAN_SEED,
                 phase_seed=PHASE_SEED, reference_file=ref.file, reference_sha256=ref.sha256,
                 reference_start_sample=int(ref.start_sample),
                 reference_stop_sample_exclusive=int(ref.stop_sample_exclusive),
                 late_reference_rank=int((meta[(meta.tool==HELD) & (meta.stage_code==2)].run < ref.run).sum()+1),
                 actual_wear_um=float(ref.wear), conditioned_wear_um=float(plan["wear"][idx]),
                 eligible_count=candidates, condition_distance=qdist, generated_index_zero_based=idx,
                 left_source_file=meta.file.iloc[left], right_source_file=meta.file.iloc[right],
                 measured_fs_hz=observed_fs, nominal_fs_hz=FS, n=N, max_measured_time_jitter_s=max_jitter,
                 time_display_start=start, time_display_stop_exclusive=start+time_n,
                 frequency_display_max_hz=FREQ_MAX, frequency_spacing_hz=FS/N,
                 target_generated_mean_N=(generated[idx,:3]*state["mean_scale"]+state["mean_center"]).tolist(),
                 reconstructed_mean_N=generated_wave.mean(axis=1).tolist(), measured_mean_N=measured_wave.mean(axis=1).tolist(),
                 initial_core_rmse_standardized=init_rmse, final_core_rmse_standardized=float(np.sqrt(np.mean(err**2))),
                 final_core_max_abs_standardized=float(abs(err).max()), archive_sha256=archives)
    np.savez_compressed(HERE / "同一对样本与作图数据.npz", time_s=time, measured_time_s=real_time,
                        measured_N=measured_wave, feature_reconstruction_N=generated_wave,
                        frequencies_hz=frequencies, measured_amplitude_N=amplitude_spectrum(measured_wave),
                        reconstructed_amplitude_N=amplitude_spectrum(generated_wave),
                        gan_vector=generated[idx], reencoded_vector=rec_feature)
    (HERE / "样本溯源与重构核验.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({k:v for k,v in audit.items() if k != "archive_sha256"}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
