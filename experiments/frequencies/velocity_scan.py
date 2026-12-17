"""Diagnostic that uses the damage positions: TOF-only and fused grid error as a function of the
isotropic velocity, with t0 from the direct-wave fit. It shows whether a frequency fails because the
velocity fit is off or because the echo signal holds little position information. Not a valid result.

Usage:
    python experiments/frequencies/velocity_scan.py --freq 80
Writes results/vscan_<f>.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import run_frequency as rf
from rapidw.data import load_ogw, resolve_data_dir
from rapidw.geometry import Grid

VELOCITIES = np.arange(700, 2401, 25.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=int, required=True)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)
    fk = args.freq
    grid = Grid()
    truth = rf.true_cm()
    vel = rf.m0_fit(fk)
    data = load_ogw(fk, resolve_data_dir(args.data_dir))
    Rn = rf.fu.standardise(rf.fu.rapidw_maps(data, "obs"))
    z, zh, _, vgrid, _ = rf.echo_features(data, fk, vel)
    rows = []
    for v in VELOCITIES:
        vv = dict(vel, v0=float(v))
        t_min = rf.p3.direct_times(vgrid, (vel["t0_s"], np.full(len(vgrid), v))) - 2.5 / (fk * 1e3)
        Sn = rf.fu.standardise(rf.tof_maps(z, zh, t_min, vv, grid))
        e_s = np.linalg.norm(rf.fu.argmax_cm(Sn, grid) - truth, axis=1)
        e_f = np.linalg.norm(rf.fu.argmax_cm((1 - rf.ALPHA) * Sn + rf.ALPHA * Rn, grid) - truth, axis=1)
        rows.append({"v0": float(v), "tof_mean_cm": float(e_s.mean()), "fusion_mean_cm": float(e_f.mean()),
                     "fusion_median_cm": float(np.median(e_f))})
        print(f"{fk} kHz v {v:6.0f}: TOF {e_s.mean():5.2f}  fusion {e_f.mean():5.2f} (median {np.median(e_f):5.2f})",
              flush=True)
    out = {"frequency_khz": fk, "t0_s": vel["t0_s"], "fitted_v0": vel["v0"], "rows": rows}
    (rf.RES / f"vscan_{fk}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
