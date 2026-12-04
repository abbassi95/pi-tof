# Phase 3: features of the waves scattered at the damage

OGW 1, 40 kHz, 28 damage positions, 36 paths (T1-T6 to T7-T12). The damaged measurements are only
available downsampled to 500 kHz (636 samples, one measurement per damage), so this phase works on
that data. Run with

```powershell
$env:PYTHONPATH = "experiments/phase3"
python experiments/phase3/phase3_echo.py --data-dir D:\path\to\arrays
python experiments/phase3/plot_phase3.py
```

It needs the Phase 1 arrival times (`experiments/phase1/results/arrival_times.npz`) to refit the
Phase 2 velocity models (about 1 minute). Results are in `results/summary.json`; the SNR traces for
Phase 4 are in `results/echo_snr_obs.npz` and `results/echo_snr_fixed.npz`.

## Method

1. Baseline. Two rules that use no labels: a fixed baseline (number 10, as in the thesis code) and the
   baseline with the smallest residual energy among the 60 (optimal baseline selection, OBS).
2. Residual and envelope. The residual damaged - baseline is cross-correlated with the 5-cycle
   excitation, and the envelope of the result is taken. This is the same peak estimator as in Phase 1,
   so the offset t0 of the velocity models applies unchanged.
3. Noise floor. Each healthy baseline is treated as a test measurement with the same rule, and the
   envelope of its residual is computed in the same way. The 95th percentile over the 60 baselines,
   per path and time, is the noise floor. The ratio z(t) = envelope / noise floor is the feature passed
   to Phase 4.
4. Evaluation. Only here are the damage positions used. The expected echo time A-damage-S is
   t0 + |AD| / v(φ_AD) + |DS| / v(φ_DS), for the velocity models M0 (isotropic), M2 (Bayesian
   Mindlin fit) and M3 (PINN) of Phase 2. For each damage and path, z is read at that time and the
   nearest local maximum of z (above 2) is found within ±60 µs. A delay-and-sum scan (sum of log(1 + z)
   at the expected times of every grid point, maximum taken) gives a first localisation check.

The time base was checked on the healthy direct waves in the downsampled data: the envelope peaks lie
1.1 µs after the M2 prediction (median over the 36 paths).

## Results

![Phase 3 echoes](results/phase3_echo.png)

### The feature

With OBS, 99 % of the healthy z values after the start of the direct wave are below 1.22, and 99 % of
the damaged ones below 12.4. At the expected echo time the median z is 3.2-3.6, depending on the
velocity model. OBS chose a baseline from the same measurement block as the damage in only 43 % of the
cases, but it gave slightly better results than the fixed baseline for all three models (delay-and-sum
6.4 against 7.4 cm with M0).

The feature depends on how far the damage is from the path (excess path length = |AD| + |DS| - |AS|):

| Excess path | Pairs | Median z at the expected time (M0) | Nearest peak within 20 µs (M0) |
|---|---|---|---|
| 0-3 cm | 351 | 5.3 | 27 % |
| 3-10 cm | 314 | 2.8 | 32 % |
| 10-25 cm | 253 | 2.7 | 51 % |
| 25-80 cm | 90 | 4.0 | 54 % |

For damages close to the path the residual is mainly the change of the direct wave, and its peak lies
about 23 µs before the expected echo. Damages 3-10 cm off the path give the weakest and least defined
signal. Far damages give separate echoes, and about half of them are found within 20 µs.

### The velocity models at the echoes

The echo legs run in all directions; 36 % of them lie in the directions 0-47° and 133-180°, where
no transducer pair measures the direct wave. For the separate echoes (excess path above 10 cm), the
nearest SNR peak lies after the time expected by each model:

| Model | Offset, 10-25 cm | Offset, 25-80 cm | Delay-and-sum error, mean (median) |
|---|---|---|---|
| M0 isotropic, 1183 m/s | +1.7 µs | +2.4 µs | 6.4 cm (4.8 cm) |
| M2 Bayesian Mindlin | +15.7 µs | +14.7 µs | 9.8 cm (5.7 cm) |
| M3 PINN | +11.6 µs | +13.3 µs | 8.0 cm (4.6 cm) |

With OBS. Paired bootstrap over the 28 damages, 90 % intervals: delay-and-sum error M2 - M0 = 1.5 to
5.6 cm, M3 - M2 = -3.6 to -0.5 cm. Mean log z at the expected times M2 - M0 = -0.16 to -0.04. The order
M0 better than M3 better than M2 is the same with the fixed baseline.

So the echoes arrive later than M2 and M3 predict, by 12-16 µs, and match the slower isotropic model.
A third of the echo legs run in the directions without direct-wave data, where M2 gives 1300-1350 m/s
against 1183 m/s for M0. M3, which gives 1290-1330 m/s at 130-170°, lies between the two. This
means that the real A0 velocity in these directions is lower than the Mindlin model fitted to the
direct waves extrapolates.

This agrees with Phase 1 and 2: the long diagonal pairs at the edge of these directions (48-54° and
118-132°) arrived later than the models, and the outlier component of the Phase 2 likelihood treated
them as outliers. At least part of that delay is now likely to be real, a lower velocity, and not
overlap with reflections.

Two other explanations are not excluded. A constant extra delay at the scatterer (the bonded mass)
would also make echoes late, but it would shift all bins by the same amount for all models, which is
not what is seen (M0 is close to zero for the far echoes). A finite size of the mass would make
echoes earlier, not later.

## Consequences for Phase 4

1. The feature z(t) with OBS is the input of the TOF map. It is normalised per path and time, so paths
   with high noise get less weight automatically.
2. The velocity model is the main open question. On the direct waves M2 is best (Phase 2); on the
   echoes M0 is best and M2 worst. The directions 0-47° and 133-180° decide this, and only the echoes
   measure them.
3. Damages 0-3 cm off a path give their information at the direct-wave time, not at the echo time. The
   TOF map should treat this part (a change of the direct wave, as in RAPID) separately from the
   separate echoes.

## Refit of the velocity models with the long diagonals kept (option B)

Run with `python experiments/phase3/velocity_refit.py` after `phase3_echo.py` (about 50 minutes with the
cross-validation), then `python experiments/phase3/plot_refit.py`. Results are in
`results/summary_refit.json`.

The likelihood is now a plain Gaussian, without the outlier component of Phase 2. Pairs are removed only
by a check that uses no damage labels: the difference peak - onset of Phase 1 grows linearly with the
distance (-7.9 µs + 0.61 µs/cm, SD 8.4 µs from the median absolute deviation); where a pair deviates by more than 3 SD, the peak
estimate has locked onto another packet. This flags 12 pairs: the six row pairs with T6 or T7 already
found in Phase 1, (2-8), and five long diagonals (2-12, 5-7, 5-8, 6-7, 6-8). Two variants:

- B1: the 54 pairs that pass the check. The late diagonals (1-12) and (1-11) stay in.
- B2: all 66 pairs; for the flagged ones the arrival time is the onset plus the fitted line.

![Velocity refit](results/phase3_velocity_refit.png)

| | B1: M0 | B1: M2 | B1: M3 | B2: M0 | B2: M2 | B2: M3 |
|---|---|---|---|---|---|---|
| v at 0° (m/s) | 1166 | 1270 | 1270 | 1165 | 1142 | 1136 |
| v at 30° | 1166 | 1190 | 1090 | 1165 | 1108 | 1080 |
| v at 150° | 1166 | 1293 | 1272 | 1165 | 1210 | 1216 |
| direct waves, 11-fold (µs) | 8.6 | 6.7 | 4.4 | 9.9 | 10.3 | 7.1 |
| direct waves, one transducer out (µs) | 8.8 | 5.5 | 5.3 | 9.9 | 11.4 | 9.4 |
| echo offset, excess path above 10 cm (µs) | +1.2 | +5.9 | +2.2 | +0.3 | +1.0 | +1.8 |
| delay-and-sum, mean (median) (cm) | 6.6 (4.8) | 8.3 (4.8) | 7.5 (5.4) | 6.8 (5.3) | 7.6 (6.9) | 7.7 (6.7) |

The cross-validation errors are not comparable with Phase 2, because the likelihood and the set of pairs
differ. Paired bootstrap, 90 % intervals: in B1, M3 - M0 on held-out direct waves is -6.0 to -2.4 µs
(11-fold) and -5.7 to -2.4 µs (one transducer out); M3 - M2 is -4.4 to 0.3 and -2.6 to 1.5 µs. For the
delay-and-sum error, M2 - M0 is 0.0 to 3.8 cm (B1) and -0.3 to 1.8 cm (B2), M3 - M0 -0.6 to 2.3 cm (B1)
and -0.3 to 2.1 cm (B2).

What changes:

- The late echoes are explained. With the diagonals kept, M2 and M3 predict the far echoes to within
  2-6 µs instead of 12-16 µs. The outlier component of Phase 2 had removed the information that the
  velocity is lower towards the diagonals, and the Mindlin shape then extrapolated too fast into the
  directions without pairs.
- The localisation check no longer separates the models clearly. M0 is still slightly better, but the
  intervals touch or include zero.
- In B1, M3 predicts held-out direct waves better than M0 and, less clearly, better than M2. Its curve
  has small steps near 70°, 120° and 165° and drops to about 1080 m/s at 30-45°, where only the
  diagonal (1-12) constrains it. This part is not supported by any other pair.
- B2 brings the row pairs (1-6) and (7-12) back with onset times that are themselves late, and
  pulls v at 0° down to about 1140 m/s, below the other row pairs. The onset correction is not reliable
  for these pairs, so B1 is the cleaner variant.
- The steps in the M3 curve come from the mapping of wave-front direction to ray direction where the
  skew angle changes fast. They need smoothing before M3 is used in a map.

## Files

- `phase3_echo.py`: all computations.
- `plot_phase3.py`: the figure above.
- `results/echo_snr_obs.npz`, `results/echo_snr_fixed.npz`: z(t) (28, 636, 36), time axis, noise floor,
  start of the direct wave per path, chosen baselines.
- `results/velocity_models.npz`: v(φ) on a 0.5° grid and t0 for M0, M2 and M3 (Phase 2 fits).
- `velocity_refit.py`, `plot_refit.py`: the refit B1/B2; `results/velocity_models_refit.npz` holds its curves.
