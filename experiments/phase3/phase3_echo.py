"""Phase 3: features of the waves scattered at the damage (A0, 40 kHz).

For each damage and each of the 36 paths:
1. a baseline is chosen without labels (fixed baseline, or the baseline with the smallest residual
   energy, OBS);
2. the residual damaged - baseline is matched-filtered with the excitation, and its envelope e(t) is
   divided by the envelope of healthy-healthy residuals computed in the same way (noise floor), which
   gives a time-resolved signal-to-noise ratio z(t);
3. the expected echo time A -> damage -> S is computed with the velocity models of Phase 2, and z(t) is
   evaluated at that time. The damage positions are used only here, for the evaluation.

Usage:
    python experiments/phase3/phase3_echo.py --data-dir D:/path/to/arrays
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from rapidw.data import load_ogw, resolve_data_dir
from rapidw.geometry import OGW_DAMAGES, OGW_PAIRS, OGW_TRANSDUCERS

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "phase2"))
import phase2_velocity as p2  # noqa: E402

F0 = 40e3
FS_RAW = 10e6
STEP, CROP = 20, 10
FS = FS_RAW / STEP  # 500 kHz
T_OFF = (CROP * STEP + (STEP - 1) / 2) / FS_RAW  # time of the first downsampled sample (s)
NFFT = 2048
BLOCKS = [range(0, 20), range(20, 40), range(40, 60)]
DMG_BLOCK = [0] * 11 + [1] * 9 + [2] * 8  # measurement block of each damage (Phase 0)
EXCESS_BINS = ((0, 3), (3, 10), (10, 25), (25, 80))  # cm


def excitation(f0=F0, fs=FS):
    t = np.arange(int(round(5 / f0 * fs))) / fs
    return np.sin(2 * np.pi * f0 * t) * np.hanning(len(t))


def matched_env(sig: np.ndarray) -> np.ndarray:
    """Envelope of the cross-correlation with the excitation along axis -2 (time), lag >= 0.

    Lag index i corresponds to the time T_OFF + i / FS after the start of the excitation.
    """
    n = sig.shape[-2]
    X = np.fft.fft(excitation(), NFFT)
    Y = np.fft.fft(sig, NFFT, axis=-2)
    h = np.zeros(NFFT)
    h[0] = 1
    h[1:NFFT // 2] = 2
    h[NFFT // 2] = 1
    shape = [1] * sig.ndim
    shape[-2] = NFFT
    xc = np.fft.ifft(Y * np.conj(X).reshape(shape) * h.reshape(shape), axis=-2)
    return np.abs(xc[..., :n, :])


def times(n: int) -> np.ndarray:
    return T_OFF + np.arange(n) / FS


def path_points():
    tr = OGW_TRANSDUCERS / 100.0
    a = np.array([tr[i - 1] for i, _ in OGW_PAIRS])
    s = np.array([tr[j - 1] for _, j in OGW_PAIRS])
    return a, s


# ---------------------------------------------------------------------------------------------
# velocity models from Phase 2, as v(phi) on a 0.5 deg grid plus t0

def velocity_models(t, d, phi):
    """Refit M0, M2 and M3 on the 66 direct-wave arrival times (same code and seed as Phase 2)."""
    grid = np.radians(np.arange(0, 180, 0.5))
    out = {}
    x0 = p2.fit_model(p2.M0(), t, d, phi)
    out["M0"] = (x0[0] * 1e-6, np.full(len(grid), np.exp(x0[1])))
    x2 = p2.fit_model(p2.M2(), t, d, phi)
    out["M2"] = (x2[4] * 1e-6, p2.ray_group_speed(grid, p2.F0, p2.lam_params(x2))[0])
    m3 = p2.M3(10.0)
    x3 = m3.fit(t, d, phi, x2)
    xl, t0, _, w = m3.split(x3)
    k_m, vr_m, _, _ = p2.mindlin_grid(xl)
    out["M3"] = (t0 * 1e-6, p2.group_speed_from_delta(grid, k_m, vr_m, p2.nn_delta(w))[0])
    return grid, out


def speed(grid, v, phi):
    return np.interp(np.mod(phi, np.pi), np.r_[grid, np.pi], np.r_[v, v[0]])


def leg_time(p, q, grid, v):
    dv = q - p
    dist = np.linalg.norm(dv, axis=-1)
    ang = np.arctan2(dv[..., 1], dv[..., 0])
    return dist / speed(grid, v, ang)


def echo_times(points, grid, model):
    """Arrival time A -> point -> S for every point (..., 2) in m and every path: (..., 36)."""
    t0, v = model
    a, s = path_points()
    P = points[..., None, :]
    return t0 + leg_time(a, P, grid, v) + leg_time(P, s, grid, v)


def direct_times(grid, model):
    t0, v = model
    a, s = path_points()
    return t0 + leg_time(a, s, grid, v)


# ---------------------------------------------------------------------------------------------
# baseline choice and noise floor

def choose_baseline(sig, healthy, rule, block=None):
    """Index of the baseline for one measurement sig (n, 36) under a rule that uses no labels."""
    if rule == "fixed":
        return 10
    cand = np.arange(healthy.shape[0]) if block is None else np.array(list(block))
    e = np.sum((healthy[cand] - sig[None]) ** 2, axis=(1, 2))
    return int(cand[np.argmin(e)])


def residual_envs(data, rule):
    """Matched envelopes of damaged - baseline (28, n, 36) and of healthy - other baseline (60, n, 36)."""
    H, Dm = data.healthy, data.damaged
    nb = H.shape[0]
    bd = [choose_baseline(Dm[k], H, rule) for k in range(len(Dm))]
    env_d = matched_env(Dm - H[bd])
    bh = []
    for i in range(nb):
        others = np.delete(np.arange(nb), i)
        if rule == "fixed":
            j = 10 if i != 10 else 11
        else:
            e = np.sum((H[others] - H[i][None]) ** 2, axis=(1, 2))
            j = int(others[np.argmin(e)])
        bh.append(j)
    env_h = matched_env(H - H[bh])
    return env_d, env_h, bd, bh


def snr(env_d, env_h):
    """z(t) = e(t) / noise(t) per path, noise = 95th percentile of the healthy residual envelopes."""
    noise = np.percentile(env_h, 95, axis=0)
    floor = 0.05 * noise.max(axis=0, keepdims=True)  # avoid dividing by near-zero values before the direct wave
    return env_d / np.maximum(noise, floor)[None], noise


# ---------------------------------------------------------------------------------------------
# evaluation (uses the damage positions)

def z_at(z, t_query):
    """Linear interpolation of z (28, n, 36) at the times t_query (28, 36)."""
    n = z.shape[1]
    f = np.clip((t_query - T_OFF) * FS, 0, n - 1.001)
    i = np.floor(f).astype(int)
    w = f - i
    k, p = np.meshgrid(np.arange(z.shape[0]), np.arange(z.shape[2]), indexing="ij")
    return (1 - w) * z[k, i, p] + w * z[k, i + 1, p]


def nearest_peak_offset(z, t_exp, t_min, max_us=60.0, level=2.0):
    """Offset (us) from t_exp to the nearest local maximum of z above `level` within +-max_us, or nan."""
    n = z.shape[1]
    tt = times(n)
    out = np.full(t_exp.shape, np.nan)
    for k in range(z.shape[0]):
        for p in range(z.shape[2]):
            zz = z[k, :, p]
            loc = np.where((zz[1:-1] > zz[:-2]) & (zz[1:-1] >= zz[2:]) & (zz[1:-1] >= level))[0] + 1
            loc = loc[tt[loc] >= t_min[p]]
            if len(loc) == 0:
                continue
            dt = (tt[loc] - t_exp[k, p]) * 1e6
            j = np.argmin(np.abs(dt))
            if abs(dt[j]) <= max_us:
                out[k, p] = dt[j]
    return out


def grid_points(n=50):
    x = (np.arange(n) + 0.5) / n * 0.5  # m, cell centres on the 50 x 50 cm plate
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.stack([X, Y], axis=-1)


def localisation_scan(z, grid, model, t_min):
    """Simple delay-and-sum check: sum over paths of log(1 + z) at the expected echo times of every
    grid point; the maximum is the position estimate. Returns (28, 2) positions in cm."""
    pts = grid_points()
    te = echo_times(pts, grid, model)  # (50, 50, 36)
    n = z.shape[1]
    f = np.clip((te - T_OFF) * FS, 0, n - 1.001)
    i = np.floor(f).astype(int)
    w = f - i
    p = np.arange(36)
    valid = te >= t_min[None, None, :]
    pred = np.zeros((z.shape[0], 2))
    for k in range(z.shape[0]):
        lz = np.log1p(z[k])
        val = (1 - w) * lz[i, p] + w * lz[i + 1, p]
        S = np.sum(val * valid, axis=-1)
        ix, iy = np.unravel_index(np.argmax(S), S.shape)
        pred[k] = pts[ix, iy] * 100
    return pred


def bootstrap_mean_ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = np.nanmean(x[idx], axis=1)
    return [float(np.percentile(m, 5)), float(np.percentile(m, 95))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load_ogw(40, resolve_data_dir(args.data_dir))
    n = data.damaged.shape[1]
    print(f"damaged {data.damaged.shape}, healthy {data.healthy.shape}", flush=True)
    summary = {"frequency_khz": 40, "fs_hz": FS}

    # velocity models
    t, d, phi = p2.load_data()
    grid, models = velocity_models(t, d, phi)
    summary["models_t0_us"] = {m: float(v[0] * 1e6) for m, v in models.items()}

    # check of the time base: direct-wave peaks in the downsampled healthy data against Phase 1
    env_h0 = matched_env(data.healthy - data.healthy.mean(axis=1, keepdims=True))
    tt = times(n)
    t_dir_m2 = direct_times(grid, models["M2"])
    pk = []
    for p in range(36):
        win = np.abs(tt - t_dir_m2[p]) < 40e-6
        e = np.median(env_h0[:, :, p], axis=0)
        pk.append(tt[win][np.argmax(e[win])])
    pk = np.array(pk)
    summary["time_base_check_us"] = {"median_offset_peak_minus_M2": float(np.median(pk - t_dir_m2) * 1e6),
                                     "mad": float(np.median(np.abs(pk - t_dir_m2 - np.median(pk - t_dir_m2))) * 1e6)}
    print("time base check:", summary["time_base_check_us"], flush=True)

    # earliest time at which an echo can arrive (start of the direct wave, half a packet before its peak)
    t_min = t_dir_m2 - 2.5 / F0

    true_m = OGW_DAMAGES / 100.0
    feats = {}
    for rule in ("fixed", "obs"):
        env_d, env_h, bd, bh = residual_envs(data, rule)
        z, noise = snr(env_d, env_h)
        feats[rule] = z
        res = {"baselines_damaged": bd}
        same_block = [bd[k] in BLOCKS[DMG_BLOCK[k]] for k in range(28)]
        res["share_same_block"] = float(np.mean(same_block))
        # SNR of the healthy residuals themselves, as reference (leave-one-out noise is not used here,
        # so this is slightly optimistic for healthy data)
        zh = env_h / np.maximum(noise, 0.05 * noise.max(axis=0, keepdims=True))[None]
        late = tt[None, :, None] >= t_min[None, None, :]
        res["healthy_z_p99_late"] = float(np.percentile(zh[np.broadcast_to(late, zh.shape)], 99))
        res["damaged_z_p99_late"] = float(np.percentile(z[np.broadcast_to(late, z.shape)], 99))
        for name, model in models.items():
            te = echo_times(true_m, grid, model)  # (28, 36)
            z_exp = z_at(z, te)
            # reference: z at random times in the same window, for the same path
            rng = np.random.default_rng(0)
            t_rand = t_min[None, :] + rng.uniform(0, 1, (200, 28, 36)) * (tt[-1] - 120e-6 - t_min[None, :])
            z_rand = np.stack([z_at(z, tr) for tr in t_rand])
            auc = float(np.mean(z_exp[None] > z_rand))
            off = nearest_peak_offset(z, te, t_min)
            per_dmg = np.nanmean(np.log(z_exp), axis=1)
            pred = localisation_scan(z, grid, model, t_min)
            err = np.linalg.norm(pred - OGW_DAMAGES, axis=1)
            res[name] = {
                "median_z_at_expected": float(np.median(z_exp)),
                "share_z_above_2": float(np.mean(z_exp > 2)),
                "auc_expected_vs_random": auc,
                "mean_log_z_at_expected": float(np.mean(np.log(z_exp))),
                "mean_log_z_ci90": bootstrap_mean_ci(per_dmg),
                "per_damage_mean_log_z": per_dmg.round(3).tolist(),
                "peak_offset_median_us": float(np.nanmedian(off)),
                "peak_offset_mad_us": float(np.nanmedian(np.abs(off - np.nanmedian(off)))),
                "share_peak_within_20us": float(np.mean(np.abs(np.nan_to_num(off, nan=1e9)) <= 20)),
                "das_localisation_mean_cm": float(err.mean()),
                "das_localisation_median_cm": float(np.median(err)),
                "das_per_damage_cm": err.round(2).tolist(),
            }
            print(f"{rule:5s} {name}: median z {res[name]['median_z_at_expected']:.2f}  AUC {auc:.3f}  "
                  f"mean log z {res[name]['mean_log_z_at_expected']:.3f}  "
                  f"peak offset {res[name]['peak_offset_median_us']:+.1f} us (MAD {res[name]['peak_offset_mad_us']:.1f}) "
                  f"<20us {res[name]['share_peak_within_20us']:.2f}  DAS {err.mean():.2f} cm (median {np.median(err):.2f})",
                  flush=True)
        # by excess path length: near-path damages change the direct wave, far ones give separate echoes
        a, s_ = path_points()
        D = true_m[:, None, :]
        excess = (np.linalg.norm(D - a[None], axis=-1) + np.linalg.norm(D - s_[None], axis=-1)
                  - np.linalg.norm(a - s_, axis=1)[None]) * 100
        res["excess_cm"] = excess.round(2).tolist()
        res["by_excess"] = {}
        for lo, hi in EXCESS_BINS:
            m = (excess >= lo) & (excess < hi)
            row = {"n": int(m.sum())}
            for name, model in models.items():
                te = echo_times(true_m, grid, model)
                off = nearest_peak_offset(z, te, t_min)
                row[name] = {"median_z": float(np.median(z_at(z, te)[m])),
                             "peak_offset_median_us": float(np.nanmedian(off[m])),
                             "share_peak_within_20us": float(np.mean(np.abs(np.nan_to_num(off[m], nan=1e9)) <= 20))}
            res["by_excess"][f"{lo}-{hi}"] = row
            print(f"  excess {lo}-{hi} cm (n={row['n']}): " + " | ".join(
                f"{k} z {row[k]['median_z']:.2f} off {row[k]['peak_offset_median_us']:+.1f} us "
                f"<20us {row[k]['share_peak_within_20us']:.2f}" for k in models), flush=True)
        # model differences per damage, paired
        for a_, b_ in (("M2", "M0"), ("M3", "M2")):
            diff = np.array(res[a_]["per_damage_mean_log_z"]) - np.array(res[b_]["per_damage_mean_log_z"])
            res[f"diff_{a_}_minus_{b_}_mean_log_z_ci90"] = bootstrap_mean_ci(diff)
            de = np.array(res[a_]["das_per_damage_cm"]) - np.array(res[b_]["das_per_damage_cm"])
            res[f"diff_{a_}_minus_{b_}_das_cm_ci90"] = bootstrap_mean_ci(de)
        summary[rule] = res
        print(f"{rule}: same-block baseline {res['share_same_block']:.2f}, z p99 late healthy "
              f"{res['healthy_z_p99_late']:.2f} damaged {res['damaged_z_p99_late']:.2f}", flush=True)
        np.savez_compressed(out / f"echo_snr_{rule}.npz", z=z.astype(np.float32), t=tt, noise=noise,
                            t_min=t_min, baselines=np.array(bd))

    a, s_ = path_points()
    D = true_m[:, None, :]
    ang = np.degrees(np.mod(np.r_[np.arctan2(D[..., 1] - a[None, :, 1], D[..., 0] - a[None, :, 0]).ravel(),
                                  np.arctan2(s_[None, :, 1] - D[..., 1], s_[None, :, 0] - D[..., 0]).ravel()], np.pi))
    h, edges = np.histogram(ang, bins=np.arange(0, 181, 15))
    summary["echo_leg_directions"] = {"bin_edges_deg": edges.tolist(), "count": h.tolist(),
                                      "share_in_gaps": float(np.mean((ang < 47) | (ang > 133)))}
    np.savez(out / "velocity_models.npz", grid=grid, **{f"v_{m}": v[1] for m, v in models.items()},
             **{f"t0_{m}": v[0] for m, v in models.items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("done")


if __name__ == "__main__":
    main()
