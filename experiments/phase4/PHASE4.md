# Phase 4: probabilistic TOF map

OGW 1, 40 kHz, 28 damage positions, 36 paths. Run with

```powershell
$env:PYTHONPATH = "experiments/phase4"
python experiments/phase4/phase4_tof_map.py --data-dir D:\path\to\arrays
python experiments/phase4/plot_phase4.py
```

It needs the Phase 3 results (`echo_snr_obs.npz`, `velocity_models_refit.npz`, `summary_refit.json`).
Results are in `results/summary.json`; the maps passed to Phase 5 are in `results/tof_maps.npz`.

## Method

Input is the echo SNR z(t) of Phase 3 (OBS baseline, envelope of the matched-filter residual divided
by the 95th percentile of healthy residuals). For every grid point x (1 cm cells) and path p, the
expected echo time is

    tau_p(x) = t0 + |A_p x| / v(φ_Ax) + |x S_p| / v(φ_xS)

with one of the B1 velocity models of Phase 3: M0 (isotropic, 1166 m/s), M2 (Bayesian Mindlin fit)
and M3 (PINN). The M3 curve was smoothed with a Fourier series up to cos/sin 8φ to remove the steps
found in Phase 3; this changes it by 7 m/s RMS (40 m/s at most) and leaves M2 unchanged within
0.1 m/s.

The map is S(x) = Σ_p g(z~_p(tau_p(x))), where z~ is z smoothed in time with a Gaussian of width
σ_t equal to the residual SD of the velocity model on the direct waves (19.8, 16.6 and 11.1 µs for M0,
M2 and M3). This is how the timing uncertainty of the model enters the map. The same map is computed for
each of the 60 healthy baselines, tested against the other 59. The position estimate is the maximum.

Reference on the same data and baselines: the thesis method with the corrected time base of Phase 0
(one TOF per path, binary ellipse band of ±2 cm, v = 1220.6 m/s).

## Choice of the map

The plan was to normalise the map by the healthy maps, T(x) = (S(x) - mean_0(x)) / sd_0(x). This failed:
16-19 cm instead of about 7 cm. The healthy mean and SD vary little over the plate (12-13 and 5-6.3), but
the damaged maps are much larger (S - mean_0 around 30-40), so the 25 % spatial variation of sd_0
reshapes the whole map and moves the maximum. Subtracting the mean alone does not have this problem.

Since this choice was made after looking at the errors, all variants were evaluated and the choice was
repeated by leave one damage out (best variant on 27 damages, error on the 28th). Variants: 3 velocity
models, with and without the time kernel, 4 score functions g (log(1 + z), z, max(z - 1, 0) and its
square) and 3 normalisations (none, mean subtracted, z-score), 72 in total. Mean errors in cm:

| Model, kernel | log(1+z) none | log(1+z) mean | log(1+z) z-score | z mean | max(z-1,0) mean | max(z-1,0)^2 mean |
|---|---|---|---|---|---|---|
| M0, no kernel | 6.63 | 6.92 | 18.9 | 8.37 | 8.68 | 11.8 |
| M0, kernel | 7.24 | 5.88 | 19.2 | 8.30 | 8.10 | 12.1 |
| M2, no kernel | 8.27 | 7.18 | 14.5 | 8.81 | 11.0 | 12.8 |
| M2, kernel | 7.30 | 6.88 | 18.0 | 8.21 | 8.13 | 14.5 |
| M3, no kernel | 7.60 | 7.35 | 16.9 | 10.7 | 10.9 | 11.5 |
| M3, kernel | 7.56 | 7.23 | 16.4 | 9.97 | 9.89 | 12.4 |

Compressing z with the logarithm is clearly better than the sharper scores. Leave one damage out
chose the same variant in all 28 folds: M0, time kernel, log(1 + z), mean subtracted. Its error with
this selection is therefore the same, 5.88 cm. This variant is the main map from now on, for all three
velocity models.

## Results

![Phase 4 TOF maps](results/phase4_tof_maps.png)

| Method | Mean error | Median error | Mean x error | Mean y error |
|---|---|---|---|---|
| thesis method, corrected time base | 5.88 cm | 5.00 cm | 1.81 cm | 5.25 cm |
| TOF map, M0 | 5.88 cm | 3.67 cm | 2.34 cm | 5.18 cm |
| TOF map, M2 | 6.88 cm | 4.40 cm | 3.12 cm | 5.71 cm |
| TOF map, M3 | 7.23 cm | 5.61 cm | 2.70 cm | 6.36 cm |

Paired bootstrap over the damages, 90 % intervals of the mean difference: TOF map M0 - thesis -1.8 to
2.0 cm; M2 - M0 0.2 to 1.9 cm; M3 - M0 0.0 to 2.8 cm.

- The TOF map with M0 is as good as the thesis method on average and better in the median. It is
  better for 16 of the 28 damages. It is more often very close (13 damages within 3 cm against 8),
  and it has two large failures (D4, 15.7 cm, and D16, 26.2 cm) where the thesis method is right.
  For D16 the maximum lies at the transducer T7 at the corner; the maps have high values close to the
  transducers, where many paths give short expected times.
- The velocity model: M0 is better than M2 and M3 in the maps, although M3 predicts the direct waves
  best (median residual 5.7 against 7.5 µs for M0). One reason is the time kernel: M0 has the widest
  kernel (19.8 µs), which also absorbs errors of the echo picks and of the scatterer. Without the
  kernel, and with the mean subtracted, the three models are closer (6.9, 7.2 and 7.4 cm). Within the precision available with 28
  damages, the direction dependence of the velocity does not improve the localisation.
- Detection: the maximum of every damaged map (34 to 55) lies above the 95th percentile of the
  healthy maps (12.2). The healthy maps therefore separate damaged from undamaged states completely for
  these 28 cases, which the thesis count map does not provide.
- The error is still mainly in y (5.2 cm against 2.3 cm in x), as for RAPID-W and the thesis method.

## Consequences for Phase 5

1. The fusion uses the mean-subtracted TOF map with M0, and M2 and M3 as alternatives. The maps are
   continuous and have a healthy reference, so they can be combined with RAPID-W as likelihoods
   instead of counts.
2. The failures of the TOF map (D4, D16) and of the thesis method (D17, D20) are at different damages.
   This is the situation in which a fusion can help.
3. The high values near the transducers are a systematic artefact. A prior or a mask near the
   transducers would remove D16, but it has to be justified without the labels.

## Files

- `phase4_tof_map.py`: all computations, including the 72 variants and the leave-one-damage-out choice.
- `plot_phase4.py`: the figure above.
- `results/tof_maps.npz`: mean-subtracted maps (28, 50, 50) for M0, M2 and M3, grid in cm, baselines.
- `results/velocity_models_phase4.npz`: the velocity curves used, with the smoothed M3.
