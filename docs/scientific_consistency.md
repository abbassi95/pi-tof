# Check of the numbers

This page lists what was compared before the figures, animations and documentation were redesigned, and what was
corrected. No experiment, algorithm or stored result was changed.

## Two sets of values for the final method

| | Fixed weight | Leave one damage out |
|---|---|---|
| Where it appeared | `phase6/media/fig2_results.png` | README |
| Mean, median, within 3 cm | 3.4 cm, 2.5 cm, 18 of 28 | 3.7 cm, 2.6 cm, 17 of 28 |
| Weight | $a$ = 0.2 for all damages, selected on the same 28 | selected without the tested damage |
| Key in `phase8/results/evaluation.json` | `Fused particle filter, Phase 6 (a = 0.2)` | `Fused particle filter, setting chosen per fold` |

Both sets are correct for their protocol. They differ in one damage: for D20 the other 27 damages select $a$ = 0.4 and a
time width of 10 µs, and its error rises from 0.5 to 9.2 cm. The held-out values are now used everywhere as the main
result. The fixed weight appears only as a separate row with its protocol, and as the reference of the ablations, which
were run with it. The old figure is kept as a record of Phase 6.

## Corrections in the texts

| Statement before | Now | Reason |
|---|---|---|
| RAPID-W with fixed baseline: 10.5 cm | 10.4 cm | the stored value is 10.447 cm |
| 50 % region contains 16 of 28, radius 6.0 cm | 15 of 28, radius 5.9 cm | held-out values of Phase 8; the older ones used 0.2 for all |
| The cloud shrinks from about 20 to 2 cm | from 20 to 2.3 cm for D15; final size 1.6 to 8.4 cm over all damages | the statement was true for the example only |

## Checks

| Check | Result |
|---|---|
| Summary values of all methods follow from the stored errors | yes, `tests/test_numbers.py` |
| README tables equal `evaluation.json` | yes, `tests/test_numbers.py` |
| Errors recomputed from the stored estimates and the damage positions | equal within 0.01 cm |
| Particle filter repeated for D4, D10, D20 and D26 | identical estimates |
| Final states used in the figures and animations, all 28 damages | give the stored errors |
| Errors of the fused map for all shares recomputed from the maps | equal to `fusion_summary.json` |
| Size of the 90 % regions recomputed | equal to `evaluation.json` within 0.02 cm |
| Group velocity of the calculated wave field against the stored fit of Phase 3 | within 1 m/s (six directions) |
| Calculated arrival against the measured direct wave, actuator T4 | within 25 µs for five of six sensors; for T9 a later packet is higher in the measurement |

The figure and animation scripts stop with an error if a recomputed value no longer agrees with the result files.

## What is measured and what is calculated

- Signals, echo signals, maps, particles, estimates and errors come from the OGW measurements.
- The wave field in figure 1b and in the animations `pi_tof_hero` and `wave_propagation` is calculated with the fitted
  plate model. It contains the A0 mode, one reflection per edge and a point scatterer. The strength of the scatterer is
  chosen for the drawing. In the measurements the peak
  of the change caused by the damage is 5 to 7 % of the peak of the signal (median over the paths, for each damage).
- The animations of the particle filter show the stored states only. Between two states the picture is crossfaded; no path between them is
  drawn.

## Choice of the examples

D15 is used as the example because its error (2.5 cm) is close to the median and it lies away from the plate edges. D4,
the worst case, and D21, a small error outside the 90 % region, are shown in the uncertainty figure. D18 is shown in
the fusion animation because RAPID-W makes it worse. The gallery contains all 28 damages.

## Open points

- The evaluation leaves out one damage at a time, but the neighbouring positions of its group stay in the selection.
- The method itself was developed on the 28 damages, so all errors on them can be optimistic.
- The checker of the report layer misses wrong statements that contain correct numbers.
- `paper_figures/` and `AI_ENHANCEMENT_ASSESSMENT.md`, which are not under version control, were not checked and not used.
