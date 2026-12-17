# Phase 8: evaluation

OGW 1, 40 kHz, 28 damage positions. Run with

```powershell
$env:RAPIDW_DATA_DIR = "D:\path\to\arrays"
$env:PYTHONPATH = "experiments/phase5;experiments/phase6"
python experiments/phase8/ablations.py --tag full
python experiments/phase8/ablations.py --tag nested_d20 --a 0.4 --damages 19
python experiments/phase8/ablations.py --tag no_rapidw --a 0
python experiments/phase8/ablations.py --tag rapidw_only --a 1
python experiments/phase8/ablations.py --tag rapidw_fixed --rapidw fixed
python experiments/phase8/ablations.py --tag no_ref --ref none
python experiments/phase8/ablations.py --tag vel_M2 --velocity M2
python experiments/phase8/ablations.py --tag vel_M3 --velocity M3
python experiments/phase8/ablations.py --tag n1000 --n 1000
python experiments/phase8/ablations.py --tag stages3 --stages 60,25,10
python experiments/phase8/ablations.py --tag seed1 --seed-offset 1
python experiments/phase8/ablations.py --tag seed2 --seed-offset 2
$env:PYTHONPATH = "experiments/phase7"
python experiments/phase8/evaluate.py
python experiments/phase8/plot_phase8.py
```

The filter takes 7 to 20 s per damage. Results are in `results/evaluation.json` and `results/tables.md`.

## Method

All methods are scored on the same 28 damages by the distance between estimate and true position.
Settings are chosen without the test damage wherever a method has settings. The fused filter of Phase 6
used a = 0.2 for all damages, the setting chosen in 27 of 28 folds; here D20 is rerun with its own
choice (a = 0.4), so the final row is fully held out. The Phase 7 posterior of D20 is likewise built from
the map of that setting, with a temperature fitted on the other 27 damages.

Paired comparisons with the final method: mean difference with a 90 % bootstrap interval (20 000
resamples), the number of damages better or worse by more than 0.5 cm, and a two-sided sign-flip
permutation test of the mean difference (100 000 flips).

The ablations change one thing at a time in the Phase 6 filter. The velocity curves M2 and M3 are
represented in the filter by its mean speed and 4 harmonics, fitted to the curves (largest deviation
1 m/s for M2).

## Results

Difference: method minus the final method (positive = the method is worse).

| Method | Mean (90 % interval) | Median | Within 3 cm | Difference (90 % interval) | Better / worse | p |
|---|---|---|---|---|---|---|
| RAPID-W, fixed baseline | 10.45 (7.4 to 13.7) | 6.64 | 12 | +6.72 (+3.7 to +9.9) | 10 / 15 | 0.002 |
| RAPID-W, OBS baseline | 9.52 (6.7 to 12.5) | 8.15 | 12 | +5.79 (+3.0 to +8.8) | 10 / 14 | 0.002 |
| TOF method of the thesis | 5.88 (4.6 to 7.4) | 5.00 | 8 | +2.15 (+0.9 to +3.5) | 7 / 19 | 0.010 |
| TOF map, Phase 4 | 5.88 (4.2 to 7.8) | 3.67 | 13 | +2.15 (+0.7 to +3.8) | 8 / 20 | 0.026 |
| Particle filter, TOF only, Phase 5 | 4.17 (3.5 to 4.9) | 3.80 | 7 | +0.44 (-0.5 to +1.3) | 7 / 16 | 0.44 |
| Fused map, Phase 6 | 3.74 (2.7 to 4.9) | 2.24 | 18 | +0.01 (-0.5 to +0.6) | 9 / 6 | 0.98 |
| Fused particle filter, held out | 3.73 (2.8 to 4.7) | 2.59 | 17 | | | |

With its own setting D20 has an error of 9.2 cm instead of 0.5 cm, which raises the mean of the fused
filter from 3.42 to 3.73 cm. The fused filter is clearly better than RAPID-W, the thesis method and the
Phase 4 map. Against the Phase 5 filter it is better on 16 damages and worse on 7 and has more damages
within 3 cm (17 against 7), but the mean difference is not significant. The edge weight of the Phase 5
filter was chosen after looking at its errors, which favours that row.

Ablations, difference to the Phase 6 filter (3.42 cm):

| Variant | Mean | Difference (90 % interval) | Better / worse | p |
|---|---|---|---|---|
| no RAPID-W (a = 0) | 5.71 | +2.29 (+1.0 to +3.8) | 4 / 18 | 0.001 |
| RAPID-W only (a = 1) | 8.79 | +5.37 (+3.0 to +8.0) | 11 / 16 | 0.001 |
| RAPID-W with fixed baseline | 3.56 | +0.13 (-0.3 to +0.6) | 2 / 4 | 0.72 |
| no healthy reference in the echo score | 3.52 | +0.10 (-0.1 to +0.3) | 0 / 1 | 0.67 |
| velocity M2 (Bayesian Mindlin) | 4.85 | +1.43 (+0.2 to +2.8) | 9 / 9 | 0.09 |
| velocity M3 (PINN) | 4.78 | +1.36 (+0.3 to +2.6) | 9 / 11 | 0.07 |
| 1000 particles instead of 4000 | 3.36 | -0.06 (-0.1 to 0.0) | 1 / 0 | 0.06 |
| 3 stages instead of 5 (60, 25, 10 us) | 4.15 | +0.73 (+0.2 to +1.3) | 5 / 16 | 0.03 |

- The fusion with RAPID-W is the component that matters. Each map alone is worse.
- The RAPID-W baseline rule and the healthy reference change little in the filter.
- The direction-dependent velocity models M2 and M3 do not help at 40 kHz. Their medians are close to
  that of M0 (2.58 and 2.72 against 2.52 cm), but a few damages get large errors. This agrees with
  Phase 4, where M0 was also the best model in the maps.
- 1000 particles are enough; fewer stages make the result worse.
- Seeds 0, 1 and 2 give means of 3.42, 3.42 and 3.40 cm. The error of a damage changes by 0.06 cm on
  average between seeds and by 0.31 cm at most.

Posterior with the setting chosen per fold (Phase 7 repeated): the 90 % region contains 24 of 28
damages, the 50 % region 15 of 28, and the 90 % region has a mean radius of 5.9 cm.

![Phase 8 evaluation](results/phase8_evaluation.png)

## Other frequencies

`experiments/frequencies/` runs Phases 3 to 6 at 60, 80, 100 and 120 kHz with every setting frozen at
its 40 kHz value; only the velocity fit on the direct waves, the matched filter and the noise floor are
recomputed. The fused filter then has mean errors of 6.6, 13.9, 12.2 and 25.6 cm. The main cause is the
velocity fit: above 60 kHz the direct-wave peaks give 913 to 1025 m/s, and at 120 kHz the fit locks onto
the S0 mode (1882 m/s), while the echoes are fitted best at about 1225 to 1275 m/s at all frequencies.
With that velocity, found with the true positions and therefore only a check, the fused map reaches
4.5 cm at 80 kHz. RAPID-W alone also gets worse with frequency (13 to 24 cm). The method is evaluated at
40 kHz only.

## Files

- `ablations.py`: the fused filter with one change at a time.
- `evaluate.py`: comparison table, ablation table, seeds and the held-out posterior.
- `plot_phase8.py`: `results/phase8_evaluation.png`.
- `results/tables.md`: the tables above with all digits.
