"""Echo SNR z(t) of the 60 healthy baselines (OBS rule, noise floor leave one out).

These traces are the reference for the particle filter score: for every path and time they show how
large z is when there is no damage. Saved to results/healthy_z_obs.npz.
"""

from __future__ import annotations

import argparse

import numpy as np

from common import HERE, load_z, p3, p4
from rapidw.data import load_ogw, resolve_data_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)
    data = load_ogw(40, resolve_data_dir(args.data_dir))
    env_d, env_h, bd, bh = p3.residual_envs(data, "obs")
    z, _ = p3.snr(env_d, env_h)
    z_saved, _, _ = load_z()
    print("damaged z max abs difference to the Phase 3 file:", float(np.abs(z - z_saved).max()))
    zh = p4.healthy_z_loo(env_h)
    out = HERE / "results" / "healthy_z_obs.npz"
    np.savez_compressed(out, zh=zh.astype(np.float32), baselines=np.array(bh))
    print("saved", out, zh.shape, "p99", float(np.percentile(zh, 99)))


if __name__ == "__main__":
    main()
