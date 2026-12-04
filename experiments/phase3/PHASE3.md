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

## Files

- `phase3_echo.py`: all computations.
- `plot_phase3.py`: the figure above.
- `results/echo_snr_obs.npz`, `results/echo_snr_fixed.npz`: z(t) (28, 636, 36), time axis, noise floor,
  start of the direct wave per path, chosen baselines.
- `results/velocity_models.npz`: v(φ) on a 0.5° grid and t0 for M0, M2 and M3.
