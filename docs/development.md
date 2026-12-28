# Development history

The method was developed in ten phases. Every phase has a report with its method, results and files. This page
collects the main findings, including the ones that did not work.

| Phase | Content | Report |
|---|---|---|
| 0 | Diagnosis of RAPID-W and of the TOF method of the thesis | [PHASE0](../experiments/phase0/PHASE0.md) |
| 1 | Arrival times of the direct waves | [PHASE1](../experiments/phase1/PHASE1.md) |
| 2 | Velocity models: constant, Mindlin, Bayesian Mindlin fit, PINN | [PHASE2](../experiments/phase2/PHASE2.md) |
| 3 | Features of the waves scattered at the damage | [PHASE3](../experiments/phase3/PHASE3.md) |
| 4 | Probabilistic TOF map | [PHASE4](../experiments/phase4/PHASE4.md) |
| 5 | Particle filter on the TOF score | [PHASE5](../experiments/phase5/PHASE5.md) |
| 6 | Fusion with RAPID-W | [PHASE6](../experiments/phase6/PHASE6.md) |
| 7 | Uncertainty and calibration | [PHASE7](../experiments/phase7/PHASE7.md) |
| 8 | Held-out evaluation, significance tests, ablations | [PHASE8](../experiments/phase8/PHASE8.md) |
| 9 | Report layer with retrieval and a language model | [PHASE9](../experiments/phase9/PHASE9.md) |

## Velocity

The velocity of the final method is the isotropic fit of the Phase 3 refit (1166 m/s). Letting each particle also
choose its own velocity curve does not find the right velocity: the score prefers about 6 % higher velocities because
of the leftover of the direct wave, and the preferred value depends on where the echo window starts. Scoring only
separate peaks of the echo signal removes this bias but loses most of the position information (mean error 14 to
16 cm), because the useful part of the signal comes right after the direct wave on paths that pass close to the damage.

The direction-dependent models predict held-out arrival times of the direct waves better than a constant velocity, but
they do not help the localisation at 40 kHz. The median error stays about the same and a few damages get large errors.

## Particle filter and fusion

The edge weight of the Phase 5 filter was chosen after looking at the errors, so its row in the result table is slightly
optimistic. Against this filter, the fused filter has more damages within 3 cm (17 against 7) and is better on 16
damages and worse on 7, but the difference in mean error is not significant.

The fusion setting (share of RAPID-W, time width, edge weight, baseline) is chosen by leaving one damage out. The share is 0.2
in 27 folds and 0.4 for D20. With 0.2 for all damages the mean is 3.4 cm instead of 3.7 cm. Three other random seeds
give means of 3.40 to 3.42 cm, and the error of a damage changes by 0.06 cm on average.

## Uncertainty

Phase 7 used the share 0.2 for all damages: 24 of 28 true positions are inside the 90 % region, 16 inside the 50 %
region, and the mean radius is 6.0 cm. Phase 8 repeated this with the setting of each fold: 24, 15 and 5.9 cm. A circle
of one radius for all damages, calibrated in the same way, needs 10.6 cm for 26 of 28. The 50 % region of the particle
cloud contains 7 of the 28 damages. No simple measure without labels ranks the errors (best rank correlation 0.25). The
damages outside the 90 % region are D4 and D17 at the left edge, and D21 and D23, which the filter places within 3 cm but
the map does not.

## Other frequencies

The chain was run at 60, 80, 100 and 120 kHz with every setting kept from 40 kHz; only the velocity fit on the direct
waves, the matched filter and the noise floor were computed again. The mean errors are 6.6, 13.9, 12.2 and 25.6 cm. Above
60 kHz the peaks of the direct waves give 913 to 1025 m/s, and at 120 kHz the fit follows the S0 mode (1882 m/s), while
the echoes are fitted best at about 1225 to 1275 m/s. With that velocity, chosen with the true positions and therefore only a
check, the fused map reaches 4.5 cm at 80 kHz. RAPID-W alone also gets worse (9.5 cm at 40 kHz, 13 to 24 cm above).

## Report layer

Of the 28 reports of the language model, 19 first drafts and 24 final versions contain only numbers that are found in the facts or in a
cited passage (template: 28). No warning is missed and no citation is invalid. The remaining errors are a word count in
three reports and a derived percentage in one. The checker tests numbers and not statements. The report of D15,
for example, says that the 90 % region comes from the particle filter, while it is computed from the fused map alone.
