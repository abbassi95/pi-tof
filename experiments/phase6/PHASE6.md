# Phase 6: fusion with RAPID-W

OGW 1, 40 kHz, 28 damage positions, 36 paths. Run with

```powershell
$env:RAPIDW_DATA_DIR = "D:\path\to\arrays"
$env:PYTHONPATH = "experiments/phase5;experiments/phase6"
python experiments/phase6/fusion.py
python experiments/phase6/pf_fusion.py
python experiments/phase6/pf_fusion.py --free-velocity
python experiments/phase6/plot_phase6.py
python experiments/phase6/make_media.py
```

It needs the Phase 5 results (`healthy_z_obs.npz`). `fusion.py` writes `results/fusion_summary.json` and
the maps in `results/fusion_maps.npz`; `pf_fusion.py` writes `results/pf_fusion_a0.2_<fixed|free>.json`.

## Method

Both methods give a score for every cell of a 1 cm grid:

- R(x), the RAPID-W map: Pearson signal difference coefficient per path, elliptical weight
  distribution with beta = 1.009 and c = 1, as in the RAPID-W package. The baseline is either fixed or
  the closest healthy baseline (OBS).
- S(x), the TOF score of Phase 5 at a fixed time width sigma (direct scatter, edge reflections with
  weight w_edge, healthy mean subtracted, M0 velocity).

Each map is standardised per damage (mean 0 and SD 1 over the plate) and the two are added:

    F(x) = (1 - a) S(x) + a R(x)

As an alternative, x is taken from one map and y from the other, the split suggested at the start of
the project.

The settings (sigma in {10, 25} us, w_edge in {0, 0.25, 0.5}, a from 0 to 1 in steps of 0.1, RAPID-W
baseline) are chosen by leaving one damage out: for each damage the setting with the lowest mean error
on the other 27 is applied to it. The weighted sum chose a = 0.2, sigma = 25 us, w_edge = 0 and the
OBS baseline in 27 of the 28 folds; for D20 it chose a = 0.4 and sigma = 10 us.

The particle filter of Phase 5 is then run on the fused score. At each stage S uses the stage's time
width and is standardised with its mean and SD over the grid of the same damage; R is read at the
particle positions by bilinear interpolation. a = 0.2 and w_edge = 0 are used for all damages
(the fully held-out version with a = 0.4 for D20 is in Phase 8).

![Method](media/fig1_method.png)

## Results

Grid maxima, settings chosen by leaving one damage out:

| Map | Mean | Median | Within 3 cm | Difference to TOF only (90 % interval) |
|---|---|---|---|---|
| TOF only (a = 0) | 4.33 cm | 4.00 cm | 10 | |
| RAPID-W only (a = 1) | 9.52 cm | 8.15 cm | 12 | +2.5 to +8.2 cm |
| Weighted sum | 3.74 cm | 2.24 cm | 18 | -1.8 to +0.7 cm |
| x from RAPID-W, y from TOF | 4.33 cm | 3.00 cm | 15 | -0.6 to +0.7 cm |
| x from TOF, y from RAPID-W | 10.27 cm | 6.98 cm | 9 | +3.2 to +9.0 cm |

The weighted sum lowers the median clearly (90 % interval of the median difference -2.1 to -0.3 cm),
the mean less clearly. Taking y from RAPID-W fails, because RAPID-W, like the TOF methods, is weakest in
y. Mean error against a for the selected sigma and w_edge: 6.2 cm at a = 0, 3.2 cm at a = 0.2, 4.8 cm at
0.5 and 9.5 cm at 1.

Particle filter on the fused score (a = 0.2, w_edge = 0):

| Velocity | Mean | Median | Within 3 cm | Corr(spread, error) |
|---|---|---|---|---|
| fixed (M0) | 3.42 cm | 2.52 cm | 18 | 0.16 |
| free | 4.09 cm | 2.89 cm | 14 | 0.42 |

Against the Phase 5 filter the fused filter is better on 16 damages and worse on 6; the 90 % bootstrap
interval of the difference in mean error is -1.4 to -0.05 cm. Against the TOF method of the thesis it is
-3.9 to -1.1 cm. With the free velocity the filter again drifts to a higher velocity (median scale
1.04) and is worse, so the fixed velocity is kept. The largest errors are D4 (13.1 cm) and D17
(10.9 cm), both close to the left plate edge.

![Results](media/fig2_results.png)

## Consequences for Phase 7

1. The fused filter with the fixed velocity is the main method.
2. The spread of its final particle cloud does not predict the error (correlation 0.16). An uncertainty
   has to come from somewhere else; Phase 7 uses the fused map itself.
3. The setting was chosen with all 28 damages in 27 folds. Phase 8 reruns D20 with its own setting.

## Files

- `fusion.py`: RAPID-W and TOF maps, the leave-one-damage-out choice of the fusion setting.
- `pf_fusion.py`: particle filter on the fused score.
- `plot_phase6.py`: `results/phase6_fusion_maps.png` and `results/phase6_results.png`.
- `make_media.py`: the figures and animations in `media/` (method, results, gallery of all damages,
  TOF map build-up, particle filter, fusion share).
