"""Phase 9: the facts a report may state, for each of the 28 damages. No damage labels are used.

For every damage: the held-out estimate of the fused particle filter (Phase 8), its posterior map
(Phase 7, setting chosen per fold), the shape of the 50 % and 90 % regions, distances to the plate
edges and transducers, the paths with the strongest echo and RAPID-W evidence, the agreement of the TOF
and RAPID-W maps, and warnings derived from the validation. The validation summary itself (errors and
coverage over all damages) is added as general facts.

Usage:
    python experiments/phase9/facts.py
Writes results/facts.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
for sub in ("phase5", "phase6", "phase7"):
    sys.path.insert(0, str(HERE.parent / sub))
import particle_filter as pf  # noqa: E402
import uncertainty as unc  # noqa: E402
from common import load_z, p3, p4  # noqa: E402
from rapidw.data import load_ogw, resolve_data_dir  # noqa: E402
from rapidw.geometry import OGW_PAIRS, OGW_TRANSDUCERS  # noqa: E402
from rapidw.sdc import pearson_sdc  # noqa: E402

RES = HERE / "results"
P6, P8 = HERE.parent / "phase6" / "results", HERE.parent / "phase8" / "results"
D20 = 19
EDGE_WARN_CM = 8.0
DISAGREE_WARN_CM = 10.0
PATHS = [f"T{i}-T{j}" for i, j in OGW_PAIRS]


def fold_maps():
    """Fused map of each damage with the setting chosen without it (a = 0.4, 10 us for D20)."""
    m = np.load(P6 / "fusion_maps.npz")
    R = unc.standardise(m["R_obs"])
    S25, S10 = unc.standardise(m["S_s25_w0.0"]), unc.standardise(m["S_s10_w0.0"])
    F = {0.2: 0.8 * S25 + 0.2 * R, 0.4: 0.6 * S10 + 0.4 * R}
    setting = [0.4 if k == D20 else 0.2 for k in range(28)]
    return F, setting, S25, R


def temperature(F, k):
    """Temperature fitted on the other 27 damages (their true positions; damage k is not used)."""
    cells = [unc.true_cell(j) for j in range(28)]
    nll = [sum(-unc.log_post(F[j], T)[cells[j]] for j in range(28) if j != k) for T in unc.TEMPS]
    return float(unc.TEMPS[int(np.argmin(nll))])


def components(mask):
    """Connected parts of a boolean grid (4-neighbours), largest first, as lists of cells."""
    seen = np.zeros_like(mask)
    parts = []
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        stack, cells = [start], []
        seen[start] = True
        while stack:
            i, j = stack.pop()
            cells.append((i, j))
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        parts.append(cells)
    return sorted(parts, key=len, reverse=True)


def region(p, level):
    """Highest-density region: mask, area (cm2), number of separate parts, and the long and short axis (cm)
    and angle (deg) of its largest part."""
    s = np.sort(p.ravel())[::-1]
    thr = s[np.searchsorted(np.cumsum(s), level)]
    mask = p >= thr
    area = int(mask.sum())
    parts = components(mask)
    big = np.array(parts[0])
    xy = np.stack([unc.GX[big[:, 0], big[:, 1]], unc.GY[big[:, 0], big[:, 1]]], 1)
    if len(big) < 3:
        return mask, area, len(parts), 1.0, 1.0, 0.0
    w, V = np.linalg.eigh(np.cov(xy.T) + np.eye(2) / 12)  # + cell size
    long_ax, short_ax = 2 * math.sqrt(3 * w[1]), 2 * math.sqrt(3 * w[0])  # full length of a uniform strip
    ang = math.degrees(math.atan2(V[1, 1], V[0, 1])) % 180
    return mask, area, len(parts), long_ax, short_ax, ang


def r1(x):
    return round(float(x), 1)


def main():
    RES.mkdir(exist_ok=True)
    full = json.loads((P8 / "abl_full.json").read_text())["rows"]
    nested = json.loads((P8 / "abl_nested_d20.json").read_text())["rows"][0]
    est = np.array([r["est_cm"] for r in full])
    est[D20] = nested["est_cm"]
    ev = json.loads((P8 / "evaluation.json").read_text())
    F, setting, S, R = fold_maps()

    z, _, t_min = load_z()
    zh = np.load(HERE.parent / "phase5" / "results" / "healthy_z_obs.npz")["zh"].astype(float)
    _, models, _, _ = p4.load_models()
    t0, v = models["M0"]
    v0 = float(np.mean(v))
    data = load_ogw(40, resolve_data_dir(None))
    tr = np.array(OGW_TRANSDUCERS, float)

    final = ev["methods"]["Fused particle filter, setting chosen per fold"]
    general = {
        "frequency_khz": 40, "n_validation_damages": 28, "credible_levels_percent": [50, 90],
        "within_threshold_cm": 3,
        "validation_mean_error_cm": r1(final["mean_cm"]), "validation_median_error_cm": r1(final["median_cm"]),
        "validation_within_3cm": final["within_3cm"],
        "validation_region90_inside": ev["posterior_nested"]["coverage_90"],
        "rapidw_mean_error_cm": r1(ev["methods"]["RAPID-W, closest baseline (OBS)"]["mean_cm"]),
        "thesis_tof_mean_error_cm": r1(ev["methods"]["TOF method of the thesis, corrected time base"]["mean_cm"]),
        "largest_validation_errors": "D4 (13.1 cm) and D17 (10.9 cm), both close to the left plate edge",
    }
    out = {"general": general, "damages": []}
    areas90 = []
    for k in range(28):
        a = setting[k]
        Fk = F[a][k]
        lp = unc.log_post(Fk, temperature(F[a], k))
        p = np.exp(lp)
        m90, area90, n90, l90, s90, ang90 = region(p, 0.9)
        _, area50, n50, l50, s50, _ = region(p, 0.5)
        areas90.append(area90)
        e = est[k]
        d_edges = {"left (x = 0)": e[0], "right (x = 50)": 50 - e[0], "bottom (y = 0)": e[1], "top (y = 50)": 50 - e[1]}
        edge = min(d_edges, key=d_edges.get)
        dt = np.linalg.norm(tr - e, axis=1)
        jt = int(np.argmin(dt))
        touches = bool(m90[0, :].any() or m90[-1, :].any() or m90[:, 0].any() or m90[:, -1].any())

        # echo evidence per path at the estimate (healthy mean subtracted, 25 us width)
        lz = pf.stage_trace(z[k], 25.0, zh, "mean")
        tau = pf.arrival_times(e[None] / 100.0, np.zeros((1, 5)), t0, v0)[0, :, 0]
        f = np.clip((tau - pf.T_OFF) * pf.FS, 0, lz.shape[0] - 1.001)
        i = np.floor(f).astype(int)
        w = f - i
        echo = (1 - w) * lz[i, np.arange(36)] + w * lz[i + 1, np.arange(36)]
        top_echo = np.argsort(-echo)[:3]
        # RAPID-W evidence per path: signal difference coefficient with the closest healthy baseline
        b = p3.choose_baseline(data.damaged[k], data.healthy, "obs")
        di = pearson_sdc(data.healthy[b], data.damaged[k])  # 1 - |correlation|
        top_di = np.argsort(-di)[:3]

        x_tof, x_rw = unc.argmax_cm(S[k]), unc.argmax_cm(R[k])
        dis = float(np.linalg.norm(x_tof - x_rw))
        warnings = []
        if d_edges[edge] < EDGE_WARN_CM:
            warnings.append(f"estimate within {EDGE_WARN_CM:.0f} cm of the {edge} edge; the largest validation "
                            "errors were for damages close to an edge")
        if touches:
            warnings.append("the 90 % region reaches the plate edge, where edge reflections make the map less reliable")
        if n90 > 1:
            warnings.append(f"the 90 % region has {n90} separate parts; the length and width refer to the largest")
        if dis > DISAGREE_WARN_CM:
            warnings.append(f"the TOF and RAPID-W maps disagree by more than {DISAGREE_WARN_CM:.0f} cm")
        out["damages"].append({
            "damage": f"D{k + 1}",
            "estimate_x_cm": r1(e[0]), "estimate_y_cm": r1(e[1]),
            "fusion_share_rapidw": a,
            "region90_area_cm2": area90, "region90_parts": n90, "region90_length_cm": r1(l90), "region90_width_cm": r1(s90),
            "region90_angle_deg": round(ang90), "region90_reaches_edge": touches,
            "region50_area_cm2": area50, "region50_parts": n50, "region50_length_cm": r1(l50), "region50_width_cm": r1(s50),
            "nearest_edge": edge, "distance_to_nearest_edge_cm": r1(d_edges[edge]),
            "nearest_transducer": f"T{jt + 1}", "distance_to_nearest_transducer_cm": r1(dt[jt]),
            "tof_map_peak_x_cm": r1(x_tof[0]), "tof_map_peak_y_cm": r1(x_tof[1]),
            "rapidw_map_peak_x_cm": r1(x_rw[0]), "rapidw_map_peak_y_cm": r1(x_rw[1]),
            "tof_rapidw_peak_distance_cm": r1(dis),
            "strongest_echo_paths": [{"path": PATHS[j], "echo_score": round(float(echo[j]), 2)} for j in top_echo],
            "strongest_rapidw_paths": [{"path": PATHS[j], "damage_index": round(float(di[j]), 4)} for j in top_di],
            "warnings": warnings,
        })
        print(f"D{k + 1:2d}: ({e[0]:4.1f}, {e[1]:4.1f}) region90 {area90:3d} cm2 in {n90} part(s) ({l90:4.1f} x {s90:4.1f} cm), "
              f"TOF-RAPID-W {dis:4.1f} cm, {len(warnings)} warnings", flush=True)
    med = float(np.median(areas90))
    for d, a90 in zip(out["damages"], areas90):
        d["region90_size_vs_median"] = "larger" if a90 > med else "smaller or equal"
    general["median_region90_area_cm2"] = round(med)
    (RES / "facts.json").write_text(json.dumps(out, indent=1))
    print("saved", RES / "facts.json")


if __name__ == "__main__":
    main()
