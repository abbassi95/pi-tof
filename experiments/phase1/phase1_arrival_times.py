"""Phase 1: arrival times of the direct A0 wave for all 66 transducer pairs (OGW 1, healthy data only).

For every frequency (40-260 kHz), pair and baseline, three estimates of the group delay are computed
from the raw 10 MHz signals:

peak   lag of the envelope maximum of the matched-filter output (packet centre), searched in a
       window around the A0 line found by a slant stack over all 66 pairs
onset  leading edge of that envelope (30 % of the peak), corrected by the same quantity of the
       excitation autocorrelation; less affected by reflections that arrive later than the direct wave
phase  group delay -d(phi)/d(omega) at the centre frequency from the phase of the cross-spectrum
       between the windowed direct packet and the excitation

All estimates include the delays of the electronics and the transducers; these are fitted in Phase 2.
The script also fits three simple models per frequency as a sanity check (the real models follow in
Phase 2):
    t = t0 + d / v                       (isotropic, one common offset)
    t = t_a + t_s + d / v                (isotropic, one offset per transducer)
    t = t0 + d / (v90 r(theta))          (r from laminate thin-plate theory, no shape parameter fitted;
                                          also with the +-45 deg directions mirrored)
Outliers above 3 scaled MAD are rejected iteratively in these fits.

Usage:
    python experiments/phase1/phase1_arrival_times.py --data-dir D:/path/to/arrays
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from rapidw.data import FREQUENCIES_KHZ, RAW_HEALTHY_FILE, RAW_SAMPLES, resolve_data_dir
from rapidw.geometry import OGW_TRANSDUCERS

from laminate import a0_velocity_ratio, abd

FS = 10e6
NFFT = 16384
PLATE = 50.0  # cm
ONSET_LEVEL = 0.3
METHODS = ("peak", "onset", "phase")

PAIRS = list(combinations(range(1, 13), 2))  # storage order of all_X_healthy.npy


def pair_geometry():
    tr = OGW_TRANSDUCERS
    a = np.array([tr[i - 1] for i, _ in PAIRS])
    s = np.array([tr[j - 1] for _, j in PAIRS])
    d = np.linalg.norm(a - s, axis=1)  # cm
    # propagation direction in [0, 180) deg from the plate x axis (= 0 deg fibre direction); theta and
    # 180 - theta differ for this layup because D16 and D26 are not zero
    ang = np.degrees(np.arctan2(s[:, 1] - a[:, 1], s[:, 0] - a[:, 0])) % 180.0
    # shortest path via one plate edge (image source), as excess over the direct path
    imgs = np.stack([np.c_[-s[:, 0], s[:, 1]], np.c_[2 * PLATE - s[:, 0], s[:, 1]],
                     np.c_[s[:, 0], -s[:, 1]], np.c_[s[:, 0], 2 * PLATE - s[:, 1]]])
    excess = (np.linalg.norm(imgs - a[None], axis=2) - d[None]).min(axis=0)
    return d, ang, excess


def excitation(f0: float) -> np.ndarray:
    t = np.arange(int(round(5 / f0 * FS))) / FS
    return np.sin(2 * np.pi * f0 * t) * np.hanning(len(t))


def analytic(X: np.ndarray, n: int, axis: int = 0) -> np.ndarray:
    """Inverse FFT of the one-sided spectrum X (full-length FFT along axis) -> analytic signal."""
    h = np.zeros(n)
    h[0] = 1
    h[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        h[n // 2] = 1
    shape = [1] * X.ndim
    shape[axis] = n
    return np.fft.ifft(X * h.reshape(shape), axis=axis)


def subsample_peak(env: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Parabolic refinement of integer peak positions j along axis 0 of env (n, m)."""
    m = np.arange(env.shape[1])
    j = np.clip(j, 1, env.shape[0] - 2)
    a, b, c = env[j - 1, m], env[j, m], env[j + 1, m]
    den = a - 2 * b + c
    off = np.where(np.abs(den) > 0, 0.5 * (a - c) / np.where(den == 0, 1, den), 0.0)
    return j + off


def onset_time(env: np.ndarray, jpk: np.ndarray, level: float) -> np.ndarray:
    """First sample (going backwards from the peak) below level*peak, linearly interpolated."""
    out = np.empty(env.shape[1])
    for m in range(env.shape[1]):
        e = env[:, m]
        pk = e[jpk[m]]
        k = jpk[m]
        while k > 0 and e[k] > level * pk:
            k -= 1
        # interpolate between k (below) and k+1 (above)
        e0, e1 = e[k], e[k + 1]
        out[m] = k + (level * pk - e0) / (e1 - e0) if e1 != e0 else k
    return out


def template_constants(f0: float):
    """Onset offset of the excitation autocorrelation envelope (s), used to correct the onset estimate."""
    w = excitation(f0)
    ac = np.correlate(w, w, mode="full")
    n = len(ac)
    env = np.abs(analytic(np.fft.fft(ac), n))
    j = int(np.argmax(env))
    k = j
    while k > 0 and env[k] > ONSET_LEVEL * env[j]:
        k -= 1
    k = k + (ONSET_LEVEL * env[j] - env[k]) / (env[k + 1] - env[k])
    return (j - k) / FS


def matched_envelope(block: np.ndarray, f0: float):
    """Matched-filter output of every baseline of one pair: (analytic xc (NFFT, n_b), X)."""
    X = np.fft.fft(excitation(f0), NFFT)
    Y = np.fft.fft(block - block.mean(axis=0), NFFT, axis=0)
    return analytic(Y * np.conj(X)[:, None], NFFT), X


def slant_stack_a0(env_mean: np.ndarray, d_m: np.ndarray):
    """Find the A0 line t = t0 + d / v in the mean envelopes of all pairs (66, n).

    Each envelope is normalised to its maximum and the envelopes are summed along lines of constant
    velocity. A0 is the slowest mode, so it is taken as the slowest local maximum of the stack that
    reaches half the largest one. Returns (v, t0, velocity grid, stack over v).
    """
    env = env_mean / env_mean.max(axis=1, keepdims=True)
    v_grid = np.geomspace(500, 7000, 400)
    t0_grid = np.arange(-30e-6, 80e-6, 1e-6)
    t = t0_grid[None, :, None] + d_m[None, None, :] / v_grid[:, None, None]  # (v, t0, pair)
    idx = np.clip(np.round(t * FS).astype(int), 0, env.shape[1] - 1)
    S = env[np.arange(66)[None, None, :], idx].sum(axis=2)  # (v, t0)
    s_v = S.max(axis=1)
    loc = np.where((s_v[1:-1] > s_v[:-2]) & (s_v[1:-1] >= s_v[2:]))[0] + 1
    strong = loc[s_v[loc] >= 0.5 * s_v.max()]
    k = strong.min() if len(strong) else int(np.argmax(s_v))
    return float(v_grid[k]), float(t0_grid[np.argmax(S[k])]), v_grid, s_v


def delays_for_block(xc: np.ndarray, X: np.ndarray, block: np.ndarray, f0: float, lo: int, hi: int,
                     onset_off: float) -> dict:
    """Delay estimates (s) per baseline from the matched-filter output xc, searching lags lo..hi."""
    n_b = block.shape[1]
    env = np.abs(xc)
    jpk = lo + np.argmax(env[lo:hi], axis=0)
    t_peak = subsample_peak(env, jpk) / FS
    t_onset = onset_time(env, jpk, ONSET_LEVEL) / FS + onset_off

    # phase method: window the direct packet in the signal (packet occupies [lag, lag + L])
    L = int(round(5 / f0 * FS))
    freqs = np.fft.fftfreq(NFFT, 1 / FS)
    band = (freqs > 0) & (np.abs(X) > 0.5 * np.abs(X).max())
    omega = 2 * np.pi * freqs[band]
    w0 = 2 * np.pi * f0
    t_phase = np.empty(n_b)
    for m in range(n_b):
        c0 = jpk[m] + L // 2  # packet centre in the signal
        half = int(0.75 * L)
        win = np.zeros(RAW_SAMPLES)
        s0, s1 = max(c0 - half, 0), min(c0 + half, RAW_SAMPLES)
        win[s0:s1] = np.hanning(s1 - s0)
        Ym = np.fft.fft((block[:, m] - block[:, m].mean()) * win, NFFT)
        phi = np.unwrap(np.angle(Ym[band] * np.conj(X[band])))
        p = np.polyfit(omega - w0, phi, 2)
        t_phase[m] = -p[1]  # derivative at omega0
    return {"peak": t_peak, "onset": t_onset, "phase": t_phase}


def robust_fit(t: np.ndarray, A: np.ndarray, n_iter: int = 5):
    """Least squares with iterative rejection of residuals above 3 scaled MAD."""
    keep = np.ones(len(t), bool)
    for _ in range(n_iter):
        coef, *_ = np.linalg.lstsq(A[keep], t[keep], rcond=None)
        res = t - A @ coef
        mad = 1.4826 * np.median(np.abs(res[keep]))
        new = np.abs(res) <= 3 * mad
        if np.array_equal(new, keep):
            break
        keep = new
    return coef, res, keep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default=str(Path(__file__).parent / "results"))
    p.add_argument("--frequencies", type=int, nargs="*", default=list(FREQUENCIES_KHZ))
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = np.load(Path(resolve_data_dir(args.data_dir)) / RAW_HEALTHY_FILE, mmap_mode="r")
    n_b = raw.shape[2]
    d_cm, ang, excess = pair_geometry()
    d_m = d_cm / 100
    D = abd()[1]
    ratio = a0_velocity_ratio(ang, D)

    T = {m: np.full((len(args.frequencies), 66, n_b), np.nan) for m in METHODS}
    ratio_mirror = a0_velocity_ratio(180.0 - ang, D)
    shapes = {"isotropic": np.ones(66), "laminate": ratio, "laminate_mirrored": ratio_mirror}
    summary = {"laminate_D_Nm": D.round(3).tolist(), "laminate_ratio": ratio.round(4).tolist(),
               "laminate_ratio_mirrored": ratio_mirror.round(4).tolist(),
               "pairs": [f"T{i}-T{j}" for i, j in PAIRS], "distance_cm": d_cm.tolist(),
               "angle_deg": ang.tolist(), "reflection_excess_cm": excess.tolist(), "frequencies": {}}
    stacks = {}
    for fi, fk in enumerate(args.frequencies):
        f0 = fk * 1e3
        fidx = FREQUENCIES_KHZ.index(fk)
        off = template_constants(f0)
        L = 5 / f0
        # pass 1: mean envelope per pair -> A0 line from the slant stack
        env_mean = np.zeros((66, NFFT))
        for p_ in range(66):
            block = np.asarray(raw[fidx, p_ * RAW_SAMPLES:(p_ + 1) * RAW_SAMPLES, :], dtype=float)
            xc, _ = matched_envelope(block, f0)
            env_mean[p_] = np.abs(xc).mean(axis=1)
        v_a0, t0_a0, v_grid, s_v = slant_stack_a0(env_mean, d_m)
        stacks[fk] = s_v
        # pass 2: per baseline, search a window around the A0 line (+-12 % in velocity, at least 0.6 L)
        for p_ in range(66):
            block = np.asarray(raw[fidx, p_ * RAW_SAMPLES:(p_ + 1) * RAW_SAMPLES, :], dtype=float)
            xc, X = matched_envelope(block, f0)
            t_pred = t0_a0 + d_m[p_] / v_a0
            half = max(0.6 * L, 0.12 * d_m[p_] / v_a0)
            lo, hi = int((t_pred - half) * FS), min(int((t_pred + half) * FS), RAW_SAMPLES - 1)
            r = delays_for_block(xc, X, block, f0, max(lo, 1), hi, off)
            for m in METHODS:
                T[m][fi, p_] = r[m]
        fs = {"slant_stack_v_a0": v_a0, "slant_stack_t0_us": t0_a0 * 1e6}
        for m in METHODS:
            tm = np.median(T[m][fi], axis=1)
            entry = {"random_std_us_median": float(np.median(T[m][fi].std(axis=1)) * 1e6)}
            for name, r_ in shapes.items():
                A = np.c_[np.ones(66), d_m / r_]
                coef, res, keep = robust_fit(tm, A)
                entry[name] = {"v90": float(1 / coef[1]), "v0": float(r_[ang == 0][0] / coef[1]) if name != "isotropic"
                               else float(1 / coef[1]), "t0_us": float(coef[0] * 1e6),
                               "rms_all_us": float(np.sqrt(np.mean(res ** 2)) * 1e6),
                               "median_abs_inliers_us": float(np.median(np.abs(res[keep])) * 1e6),
                               "rms_inliers_us": float(np.sqrt(np.mean(res[keep] ** 2)) * 1e6),
                               "n_outliers": int((~keep).sum()),
                               "outliers": [summary["pairs"][k] for k in np.where(~keep)[0]],
                               "residuals_us": (res * 1e6).round(2).tolist()}
            Ap = np.zeros((66, 13))
            for k, (i, j) in enumerate(PAIRS):
                Ap[k, i - 1] = 1
                Ap[k, j - 1] = 1
            Ap[:, 12] = d_m
            coef, res, keep = robust_fit(tm, Ap)
            entry["isotropic_per_transducer"] = {"v": float(1 / coef[12]),
                                                 "median_abs_inliers_us": float(np.median(np.abs(res[keep])) * 1e6),
                                                 "n_outliers": int((~keep).sum())}
            fs[m] = entry
        med = {m: np.median(T[m][fi], axis=1) for m in METHODS}
        spread = np.max([med[a_] - med[b_] for a_ in METHODS for b_ in METHODS], axis=0)
        fs["between_method_spread_us_median"] = float(np.median(spread) * 1e6)
        fs["onset_minus_peak_us_median"] = float(np.median(med["onset"] - med["peak"]) * 1e6)
        fs["phase_minus_peak_us_median"] = float(np.median(med["phase"] - med["peak"]) * 1e6)
        summary["frequencies"][str(fk)] = fs
        line = f"{fk:3d} kHz: stack v_A0={v_a0:.0f} t0={t0_a0 * 1e6:.0f}us |"
        for m in ("peak", "onset"):
            e = fs[m]
            line += (f" {m}: med|res| iso {e['isotropic']['median_abs_inliers_us']:.1f}"
                     f" lam {e['laminate']['median_abs_inliers_us']:.1f}"
                     f" mirr {e['laminate_mirrored']['median_abs_inliers_us']:.1f}"
                     f" (out {e['isotropic']['n_outliers']}/{e['laminate']['n_outliers']}/"
                     f"{e['laminate_mirrored']['n_outliers']}) v90 {e['laminate_mirrored']['v90']:.0f} |")
        print(line + f" spread {fs['between_method_spread_us_median']:.1f}us", flush=True)

    np.savez(out / "arrival_times.npz", frequencies=np.array(args.frequencies), distance_cm=d_cm, angle_deg=ang,
             reflection_excess_cm=excess, pairs=np.array(PAIRS),
             stack_velocity=np.geomspace(500, 7000, 400), stacks=np.array([stacks[f] for f in args.frequencies]), **T)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
