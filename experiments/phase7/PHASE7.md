# Phase 7: uncertainty and calibration

OGW 1, 40 kHz, 28 damage positions. Run with

```powershell
python experiments/phase7/uncertainty.py
python experiments/phase7/plot_phase7.py
```

It needs the Phase 6 results (`fusion_maps.npz`, `pf_fusion_a0.2_fixed.json` and its particles).
Results are in `results/uncertainty_summary.json`; the posterior maps are in `results/posterior_maps.npz`.

## Method

Two kinds of uncertainty are compared. Both are calibrated by leaving one damage out, and the coverage
is counted on the left-out damages.

Error radius around the filter estimate. The radius is r = q u, where u is a measure computed without
the labels and q is a jackknife conformal factor: the ceil(0.9 (n + 1))-th smallest ratio error / u of
the other 27 damages. Measures u:

- constant: the same radius for every damage;
- spread: size of the final particle cloud;
- disagreement: distance between the maxima of the TOF map and the RAPID-W map;
- pf_vs_grid: distance between the filter estimate and the maximum of the fused map;
- peak width: radius of the area where the fused map is within 1 SD of its maximum.

Posterior over the plate. The fused map F of Phase 6 (a = 0.2, sigma = 25 us) is turned into

    p(x) = exp(F(x) / T) / sum over the grid of exp(F / T)

The temperature T is chosen by maximum likelihood of the true positions of the other 27 damages. Its
highest-density regions give a credible region at any level. A region is counted as correct when it
contains the 1 cm cell of the true position.

The raw particle cloud is also tested: its region at level L is the circle around the cloud median that
holds the share L of the particles.

## Results

Error radius, 90 % level:

| Measure u | Rank correlation with error | Inside | Mean radius |
|---|---|---|---|
| constant | | 26 of 28 | 10.6 cm |
| spread | 0.16 | 26 of 28 | 11.7 cm |
| disagreement | -0.21 | 26 of 28 | 28.4 cm |
| pf_vs_grid | 0.25 | 26 of 28 | 9.1 cm |
| peak width | -0.02 | 26 of 28 | 10.8 cm |

The conformal factor gives the stated coverage for every measure, as it should. None of the measures
ranks the errors well, so none makes the radius much smaller than a constant one. The constant radius is
large because the errors have a long tail (D4 13 cm, D17 11 cm).

Posterior: T = 0.163 with all 28 damages, 0.145 to 0.163 in the folds. Comparison of the 90 % regions:

| 90 % region | Inside | Mean size (radius of a circle of equal area) |
|---|---|---|
| constant radius around the estimate | 26 of 28 | 10.6 cm |
| raw particle cloud | 23 of 28 | 5.7 cm |
| posterior of the fused map | 24 of 28 | 6.0 cm |

With 28 damages, between 22 and 28 inside is within the range expected by chance for a 90 % region,
and between 10 and 18 for a 50 % region. The posterior stays inside this band at almost every level
(50 % region: 16 of 28). The raw particle cloud is overconfident at the middle levels: its 50 % region
contains 7 damages. The posterior regions are about half the size of the constant radius, because they
are long and narrow along the direction in which the map is uncertain (mostly y).

The size of the posterior region does not rank the errors (rank correlation 0.05). Four damages lie
outside the 90 % region: D4 and D17 close to the left edge, and D21 and D23, which the filter places
within 3 cm but the fused map does not.

![Phase 7 uncertainty](results/phase7_uncertainty.png)

## Consequences

1. The posterior of the fused map is the uncertainty output of the method: a calibrated probability map
   and credible regions, at about the same size as the raw cloud but without its overconfidence.
2. The size of a region says little about the error of a single damage. This is reported as it is.
3. The fusion weight was chosen with all damages in 27 of 28 folds, so the coverage is slightly
   optimistic. Phase 8 repeats it with the setting chosen per fold.

## Files

- `uncertainty.py`: error radii, conformal calibration, posterior and its coverage.
- `plot_phase7.py`: `results/phase7_uncertainty.png`.
