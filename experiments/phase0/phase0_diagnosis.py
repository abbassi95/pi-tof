"""Phase 0: diagnosis of RAPID-W and of the thesis TOF method on OGW 1 (constant temperature).

1. RAPID-W error split into x and y, and its spread over the 60 baselines and over beta.
2. Reproduction of the thesis TOF localisation (Abbassi 2025, Eq. 6.4-6.16) and its x/y split.
3. Strength of the damage echo per path: residual energy against the healthy-healthy residual.

Usage:
    python experiments/phase0/phase0_diagnosis.py --data-dir D:/path/to/arrays [--out experiments/phase0/results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rapidw.core import elliptical_distributions, localize, rapid, rapid_w
from rapidw.data import load_ogw, resolve_data_dir
from rapidw.geometry import OGW_DAMAGES, OGW_PAIRS, OGW_TRANSDUCERS
from rapidw.sdc import pearson_sdc

FS_RAW = 10e6  # Hz, OGW sampling rate
STEP, CROP = 20, 10  # block mean of 20 samples, 10 blocks cropped at the start (see rapidw.data)
FS = FS_RAW / STEP  # 500 kHz after downsampling
GROUPS = [list(range(4 * g, 4 * g + 4)) for g in range(7)]


def sample_times(n: int) -> np.ndarray:
    """Absolute time (s) of each downsampled sample (centre of its block)."""
    return ((CROP + np.arange(n)) * STEP + (STEP - 1) / 2) / FS_RAW


def hilbert_env(x: np.ndarray, axis: int = 0) -> np.ndarray:
    n = x.shape[axis]
    h = np.zeros(n)
    h[0] = 1
    h[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        h[n // 2] = 1
    shape = [1] * x.ndim
    shape[axis] = n
    return np.abs(np.fft.ifft(np.fft.fft(x, axis=axis) * h.reshape(shape), axis=axis))


def excitation(f0: float, fs: float) -> np.ndarray:
    """5-cycle Hann-windowed sine (OGW excitation)."""
    t = np.arange(int(round(5 / f0 * fs))) / fs
    return np.sin(2 * np.pi * f0 * t) * np.hanning(len(t))


def path_geometry():
    tr = OGW_TRANSDUCERS
    a = np.array([tr[p - 1] for p, _ in OGW_PAIRS])
    s = np.array([tr[q - 1] for _, q in OGW_PAIRS])
    return a, s


# --------------------------------------------------------------------------------------------
# 1. RAPID / RAPID-W: x/y split and spread over baselines and beta
# --------------------------------------------------------------------------------------------

def rapid_diagnosis(data, betas, c=1.0):
    true = OGW_DAMAGES
    out = {}
    dists = {b: elliptical_distributions(beta=float(b)) for b in betas}
    n_b = data.healthy.shape[0]
    pred = {m: np.zeros((n_b, len(betas), 28, 2)) for m in ("RAPID", "RAPID-W")}
    for ib in range(n_b):
        sdc = pearson_sdc(data.healthy[ib], data.damaged)  # (28, 36)
        for jb, b in enumerate(betas):
            d = dists[b]
            for k in range(28):
                pred["RAPID"][ib, jb, k] = localize(rapid(sdc[k], d))
                pred["RAPID-W"][ib, jb, k] = localize(rapid_w(sdc[k], d, c))
    for m, p in pred.items():
        err = p - true[None, None]
        out[m] = {"pred": p, "dx": np.abs(err[..., 0]), "dy": np.abs(err[..., 1]),
                  "e": np.linalg.norm(err, axis=-1)}
    return out


# --------------------------------------------------------------------------------------------
# 2. Thesis TOF method
# --------------------------------------------------------------------------------------------

def moving_window_zero_center(sig: np.ndarray, window: int) -> np.ndarray:
    """Subtract the local mean (thesis helper), vectorised over the last axis = time axis 0."""
    k = np.ones(window) / window
    pad = window // 2
    padded = np.pad(sig, ((pad, pad),) + ((0, 0),) * (sig.ndim - 1), mode="edge")
    mean = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, padded)[: sig.shape[0]]
    return sig - mean


def thesis_tof(residual: np.ndarray, f0: float, convention: str) -> np.ndarray:
    """TOF (s) per path from the residual (n_samples, 36), as in thesis Eq. 6.4-6.6.

    The residual is zero-centred with a moving window (290 us, as in the thesis code),
    convolved with the excitation ('same' mode, so the peak marks the packet centre),
    and the TOF is taken at the maximum of the convolution.

    convention="thesis": time measured from the first sample of the cropped array, as in the
        thesis code (no correction for the crop or for the excitation centre).
    convention="physical": time of the packet centre minus the excitation centre, i.e. the travel time.
    """
    n = residual.shape[0]
    win = int(round(290e-6 * FS))
    r = moving_window_zero_center(residual, win)
    w = excitation(f0, FS)
    conv = np.stack([np.convolve(r[:, p], w, mode="same") for p in range(r.shape[1])], axis=1)
    idx = np.argmax(conv, axis=0).astype(float)
    t_abs = sample_times(n)[idx.astype(int)]
    if convention == "thesis":
        # thesis code: index in its cropped array (blocks of 29, 10 blocks cropped) divided by
        # 10 MHz / 29, i.e. the absolute time minus the crop and half a block
        return t_abs - (10 * 29 + 14) / FS_RAW
    return t_abs - 2.5 / f0  # minus the centre of the 5-cycle excitation


def tof_map(tof: np.ndarray, v: float, psi_cm: float, grid_n: int = 50) -> np.ndarray:
    """Thesis Eq. 6.15-6.16: count the paths whose ellipse band |d_APS - v*TOF| <= psi covers a point."""
    a, s = path_geometry()
    x = np.arange(grid_n, dtype=float)
    X, Y = np.meshgrid(x, x, indexing="ij")
    P = np.zeros((grid_n, grid_n))
    for k in range(len(tof)):
        d = np.hypot(X - a[k, 0], Y - a[k, 1]) + np.hypot(X - s[k, 0], Y - s[k, 1])
        P += np.abs(d - v * 100 * tof[k]) <= psi_cm  # v in m/s -> cm/s
    return P


def localize_centroid(P: np.ndarray) -> np.ndarray:
    """Maximum of the map; ties (flat tops of the count map) are resolved by their centroid."""
    idx = np.argwhere(P == P.max())
    return idx.mean(axis=0)


def tof_diagnosis(data, f0, v, psi_cm, baseline, convention):
    preds = np.zeros((28, 2))
    tofs = np.zeros((28, 36))
    for k in range(28):
        res = data.damaged[k] - data.healthy[baseline]
        tofs[k] = thesis_tof(res, f0, convention)
        preds[k] = localize_centroid(tof_map(tofs[k], v, psi_cm))
    err = preds - OGW_DAMAGES
    return {"pred": preds, "tof": tofs, "dx": np.abs(err[:, 0]), "dy": np.abs(err[:, 1]),
            "e": np.linalg.norm(err, axis=1)}


def expected_tof(v: float) -> np.ndarray:
    """Travel time A -> damage -> S (s) for every damage and path, isotropic velocity v (m/s)."""
    a, s = path_geometry()
    D = OGW_DAMAGES[:, None, :]
    d = np.linalg.norm(D - a[None], axis=-1) + np.linalg.norm(D - s[None], axis=-1)  # cm
    return d / 100 / v


# --------------------------------------------------------------------------------------------
# 3. Echo strength per path
# --------------------------------------------------------------------------------------------

def echo_strength(data, f0, v, baseline):
    """Residual energy of damaged vs healthy, relative to the healthy-healthy residual, in dB.

    Two time windows: the whole signal, and only the part after the direct wave has passed
    (where an echo from an off-path damage must arrive).
    """
    n = data.damaged.shape[1]
    t = sample_times(n)
    a, s = path_geometry()
    d_direct = np.linalg.norm(a - s, axis=1) / 100  # m
    t_end_direct = d_direct / v + 5 / f0 + 20e-6  # arrival + packet length + margin
    late = t[:, None] > t_end_direct[None, :]  # (n, 36)

    ref = data.healthy[baseline]
    others = [b for b in range(data.healthy.shape[0]) if b != baseline]
    hh = np.stack([data.healthy[b] - ref for b in others])  # (59, n, 36)
    dd = data.damaged - ref[None]  # (28, n, 36)

    def energy(r, mask=None):
        r2 = r ** 2
        if mask is not None:
            r2 = r2 * mask
        return r2.sum(axis=-2)

    out = {}
    for name, mask in (("whole", None), ("after_direct", late)):
        e_hh = energy(hh, mask)  # (59, 36)
        e_dd = energy(dd, mask)  # (28, 36)
        noise = np.median(e_hh, axis=0)  # per path
        out[name] = 10 * np.log10(e_dd / noise[None])  # (28, 36) dB above the healthy residual
        out[name + "_hh_p95"] = 10 * np.log10(np.percentile(e_hh, 95, axis=0) / noise)
    # excess path length of the damage relative to the direct path (cm)
    D = OGW_DAMAGES[:, None, :]
    d_ads = np.linalg.norm(D - a[None], axis=-1) + np.linalg.norm(D - s[None], axis=-1)
    out["excess_cm"] = d_ads - np.linalg.norm(a - s, axis=1)[None]
    return out


# --------------------------------------------------------------------------------------------

def summarise_xy(dx, dy, e):
    return {"mean_e": float(np.mean(e)), "median_e": float(np.median(e)),
            "mean_dx": float(np.mean(dx)), "mean_dy": float(np.mean(dy)),
            "groups": [{"group": f"D{4 * g + 1}-D{4 * g + 4}",
                        "mean_e": float(np.mean(e[..., idx])), "mean_dx": float(np.mean(dx[..., idx])),
                        "mean_dy": float(np.mean(dy[..., idx]))} for g, idx in enumerate(GROUPS)]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default=str(Path(__file__).parent / "results"))
    p.add_argument("--frequency", type=int, default=40)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f0 = args.frequency * 1e3

    data = load_ogw(args.frequency, args.data_dir, "processed")
    print(f"loaded {data.healthy.shape[0]} baselines, damaged {data.damaged.shape} from {resolve_data_dir(args.data_dir)}")
    summary = {"frequency_khz": args.frequency}

    # 1. RAPID / RAPID-W
    betas = np.array([1.003, 1.005, 1.009, 1.02, 1.03, 1.05, 1.08])
    rd = rapid_diagnosis(data, betas)
    jb = int(np.argmin(np.abs(betas - 1.009)))
    summary["rapid"] = {}
    for m, r in rd.items():
        s = summarise_xy(r["dx"][0, jb], r["dy"][0, jb], r["e"][0, jb])
        per_b = r["e"][:, jb].mean(axis=1)  # mean error per baseline
        per_beta = r["e"][0].mean(axis=1)
        s["baseline_spread"] = {"min": float(per_b.min()), "max": float(per_b.max()), "median": float(np.median(per_b)),
                                "by_block": [float(per_b[i:i + 20].mean()) for i in (0, 20, 40)]}
        s["beta_spread"] = {f"{b:.3f}": float(v) for b, v in zip(betas, per_beta)}
        s["all_baselines_beta1009"] = summarise_xy(r["dx"][:, jb], r["dy"][:, jb], r["e"][:, jb])
        summary["rapid"][m] = s
    np.savez(out / "rapid_predictions.npz", betas=betas, **{f"{m}_pred": r["pred"] for m, r in rd.items()})

    # 2. thesis TOF
    ref = np.load(Path(resolve_data_dir(args.data_dir)) / "tof_distance.npy") if \
        (Path(resolve_data_dir(args.data_dir)) / "tof_distance.npy").is_file() else None
    summary["tof"] = {}
    variants = {
        "thesis_convention_v1221_psi2_b10": dict(v=1220.57, psi_cm=2.0, baseline=10, convention="thesis"),
        "physical_time_v1221_psi2_b10": dict(v=1220.57, psi_cm=2.0, baseline=10, convention="physical"),
        "physical_time_v1160_psi2_b10": dict(v=1160.0, psi_cm=2.0, baseline=10, convention="physical"),
    }
    tof_results = {}
    for name, kw in variants.items():
        r = tof_diagnosis(data, f0, **kw)
        tof_results[name] = r
        summary["tof"][name] = summarise_xy(r["dx"], r["dy"], r["e"])
        print(f"TOF {name}: mean {r['e'].mean():.2f} cm, dx {r['dx'].mean():.2f}, dy {r['dy'].mean():.2f}")
    if ref is not None:
        summary["tof"]["thesis_saved_errors"] = {"mean_e": float(ref.mean()), "per_damage": ref.round(2).tolist()}
    # baseline spread of the TOF method (thesis convention)
    per_b = [tof_diagnosis(data, f0, 1220.57, 2.0, b, "thesis")["e"].mean() for b in range(data.healthy.shape[0])]
    summary["tof"]["thesis_convention_baseline_spread"] = {"min": float(np.min(per_b)), "max": float(np.max(per_b)),
                                                           "median": float(np.median(per_b))}
    # how often the picked TOF matches the expected echo time (physical time, v = 1160 m/s)
    exp = expected_tof(1160.0)
    picked = tof_results["physical_time_v1160_psi2_b10"]["tof"]
    dt = picked - exp
    summary["tof"]["pick_vs_expected_us"] = {
        "median_abs": float(np.median(np.abs(dt)) * 1e6),
        "share_within_20us": float(np.mean(np.abs(dt) < 20e-6)),
        "share_within_50us": float(np.mean(np.abs(dt) < 50e-6)),
        "share_before_expected_minus_50us": float(np.mean(dt < -50e-6)),
    }
    np.savez(out / "tof_results.npz", expected_tof=exp,
             **{f"{n}_{k}": r[k] for n, r in tof_results.items() for k in ("pred", "tof", "e")})

    # 3. echo strength
    es = echo_strength(data, f0, 1160.0, baseline=10)
    summary["echo"] = {}
    for w in ("whole", "after_direct"):
        db = es[w]
        near = es["excess_cm"] < 5
        summary["echo"][w] = {
            "median_db_all": float(np.median(db)),
            "median_db_near_path(excess<5cm)": float(np.median(db[near])),
            "median_db_far(excess>=5cm)": float(np.median(db[~near])),
            "share_paths_above_hh_p95": float(np.mean(db > es[w + "_hh_p95"][None])),
            "share_far_paths_above_hh_p95": float(np.mean((db > es[w + "_hh_p95"][None])[~near])),
            "per_group_median_db": [float(np.median(db[idx])) for idx in GROUPS],
        }
    np.savez(out / "echo_strength.npz", **es)

    # echo strength with the noise floor taken only from baselines of the same measurement block
    # (baselines 0-19, 20-39, 40-59 were recorded before D1-D11, D12-D20 and D21-D28)
    blocks = [range(0, 20), range(20, 40), range(40, 60)]
    dmg_block = [0] * 11 + [1] * 9 + [2] * 8
    db_same = np.zeros((28, 36))
    p95_same = np.zeros((28, 36))
    for k in range(28):
        bl = list(blocks[dmg_block[k]])
        ref_b = bl[-1]  # last baseline before the damage series
        hh = np.stack([data.healthy[b] - data.healthy[ref_b] for b in bl if b != ref_b])
        e_hh = (hh ** 2).sum(axis=1)
        e_dd = ((data.damaged[k] - data.healthy[ref_b]) ** 2).sum(axis=0)
        db_same[k] = 10 * np.log10(e_dd / np.median(e_hh, axis=0))
        p95_same[k] = 10 * np.log10(np.percentile(e_hh, 95, axis=0) / np.median(e_hh, axis=0))
    near = es["excess_cm"] < 5
    summary["echo"]["whole_same_block"] = {
        "median_db_all": float(np.median(db_same)),
        "median_db_near_path(excess<5cm)": float(np.median(db_same[near])),
        "median_db_far(excess>=5cm)": float(np.median(db_same[~near])),
        "share_paths_above_hh_p95": float(np.mean(db_same > p95_same)),
        "share_far_paths_above_hh_p95": float(np.mean((db_same > p95_same)[~near])),
    }

    # 4. same baseline for both methods, all 60 baselines: RAPID-W, TOF (physical time) and the hard split
    n_b = data.healthy.shape[0]
    tof_all = np.stack([tof_diagnosis(data, f0, 1220.57, 2.0, b, "physical")["pred"] for b in range(n_b)])
    tof_th = np.stack([tof_diagnosis(data, f0, 1220.57, 2.0, b, "thesis")["pred"] for b in range(n_b)])
    rw = rd["RAPID-W"]["pred"][:, jb]  # (n_b, 28, 2)
    true = OGW_DAMAGES[None]
    combos = {
        "RAPID-W": rw,
        "TOF_thesis_convention": tof_th,
        "TOF_physical_time": tof_all,
        "split_x_RAPIDW_y_TOFthesis": np.stack([rw[..., 0], tof_th[..., 1]], axis=-1),
        "split_x_RAPIDW_y_TOFphysical": np.stack([rw[..., 0], tof_all[..., 1]], axis=-1),
        "split_x_TOF_y_RAPIDW": np.stack([tof_all[..., 0], rw[..., 1]], axis=-1),
    }
    summary["same_baseline_all60"] = {}
    for name, pr in combos.items():
        err = pr - true
        e = np.linalg.norm(err, axis=-1)
        per_b = e.mean(axis=1)
        summary["same_baseline_all60"][name] = {
            **summarise_xy(np.abs(err[..., 0]), np.abs(err[..., 1]), e),
            "per_baseline_min": float(per_b.min()), "per_baseline_max": float(per_b.max()),
            "per_baseline_median": float(np.median(per_b)),
        }
    np.savez(out / "same_baseline_predictions.npz", **combos)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
