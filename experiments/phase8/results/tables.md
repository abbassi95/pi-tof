Methods, 28 damages, error in cm. Difference: method minus the fused filter with the setting chosen per fold (negative = method better). Better / worse: damages differing by more than 0.5 cm.

| Method | Mean (90 % CI) | Median | Within 3 cm | Difference (90 % CI) | Better / worse | p |
|---|---|---|---|---|---|---|
| RAPID-W, fixed baseline | 10.45 (7.4 to 13.7) | 6.64 | 12 | +6.72 (+3.7 to +9.9) | 10 / 15 | 0.002 |
| RAPID-W, closest baseline (OBS) | 9.52 (6.7 to 12.5) | 8.15 | 12 | +5.79 (+3.0 to +8.8) | 10 / 14 | 0.002 |
| TOF method of the thesis, corrected time base | 5.88 (4.6 to 7.4) | 5.00 | 8 | +2.15 (+0.9 to +3.5) | 7 / 19 | 0.010 |
| TOF map, Phase 4 (settings chosen per fold) | 5.88 (4.2 to 7.8) | 3.67 | 13 | +2.15 (+0.7 to +3.8) | 8 / 20 | 0.026 |
| Particle filter, TOF score, Phase 5 | 4.17 (3.5 to 4.9) | 3.80 | 7 | +0.44 (-0.5 to +1.3) | 7 / 16 | 0.435 |
| Fused map, Phase 6 (setting chosen per fold) | 3.74 (2.7 to 4.9) | 2.24 | 18 | +0.01 (-0.5 to +0.6) | 9 / 6 | 0.977 |
| Fused particle filter, Phase 6 (a = 0.2) | 3.42 (2.6 to 4.4) | 2.52 | 18 | -0.31 (-0.9 to +0.0) | 1 / 0 | 1.000 |
| Fused particle filter, setting chosen per fold | 3.73 (2.8 to 4.7) | 2.59 | 17 | | | |

Ablations of the fused particle filter. Difference: variant minus the Phase 6 filter.

| Variant | Mean (90 % CI) | Median | Within 3 cm | Difference (90 % CI) | Better / worse | p |
|---|---|---|---|---|---|---|
| Phase 6 filter (a = 0.2) | 3.42 (2.6 to 4.4) | 2.52 | 18 | | | |
| No RAPID-W (a = 0) | 5.71 (4.1 to 7.5) | 3.91 | 10 | +2.29 (+1.0 to +3.8) | 4 / 18 | 0.001 |
| RAPID-W only (a = 1) | 8.79 (6.5 to 11.3) | 7.94 | 9 | +5.37 (+3.0 to +8.0) | 11 / 16 | 0.001 |
| RAPID-W with fixed baseline | 3.56 (2.7 to 4.5) | 2.75 | 15 | +0.13 (-0.3 to +0.6) | 2 / 4 | 0.715 |
| No healthy reference in the echo score | 3.52 (2.6 to 4.6) | 2.49 | 17 | +0.10 (-0.1 to +0.3) | 0 / 1 | 0.671 |
| Velocity M2 (Bayesian Mindlin) | 4.85 (3.3 to 6.6) | 2.58 | 16 | +1.43 (+0.2 to +2.8) | 9 / 9 | 0.087 |
| Velocity M3 (PINN) | 4.78 (3.4 to 6.4) | 2.72 | 15 | +1.36 (+0.3 to +2.6) | 9 / 11 | 0.073 |
| 1000 particles instead of 4000 | 3.36 (2.5 to 4.3) | 2.40 | 18 | -0.06 (-0.1 to -0.0) | 1 / 0 | 0.058 |
| 3 stages instead of 5 (60, 25, 10 us) | 4.15 (3.5 to 4.9) | 3.17 | 10 | +0.73 (+0.2 to +1.3) | 5 / 16 | 0.032 |

Seeds 0, 1, 2 of the Phase 6 filter: mean 3.42, 3.42, 3.40 cm, median 2.52, 2.52, 2.45 cm; standard deviation per damage 0.06 cm on average, at most 0.31 cm.

Phase 7 posterior with the setting chosen per fold: 90 % region contains 24 of 28, 50 % region 15 of 28; mean equivalent radius of the 90 % region 5.93 cm.
