# pi-tof

Damage localisation with guided waves in composite plates, from the time of flight (TOF) of the waves
scattered at the damage. The velocity of the A0 wave depends on the propagation direction; it is
modelled with Mindlin plate theory, fitted to the arrival times of the direct waves, and compared with
a physics-informed neural network (PINN). A particle filter searches for the damage position on the
TOF score, and the score is combined with the RAPID-W map. The fused map is turned into a calibrated
probability map of the damage position. A report layer writes a short inspection report for each
result, from checked facts and retrieved passages of the documentation.

This is work in progress. The experiments are in `experiments/`, one folder per phase. Each phase
has a report (`PHASEn.md` in its folder); the main results are summarised below.

| Phase | Content | Status |
|---|---|---|
| 0 | Diagnosis of RAPID-W and of the TOF method of the thesis | done |
| 1 | Arrival times of the direct waves | done |
| 2 | Direction-dependent velocity models (isotropic, Mindlin, Bayesian Mindlin fit, PINN) | done |
| 3 | Features of the waves scattered at the damage | done |
| 4 | Probabilistic TOF map | done |
| 5 | Particle filter on the TOF score | done |
| 6 | Fusion with RAPID-W | done |
| 7 | Uncertainty and calibration | done |
| 8 | Evaluation (significance tests, ablations) | done |
| 9 | Report layer (retrieval and language model) | done |

## Method

For every path between an actuator and a sensor, the echo signal is the matched-filter envelope of the
difference between the damaged measurement and the closest healthy baseline, divided by the noise level
of the healthy measurements. A point on the plate gets a high TOF score when the echo signal is high at
the arrival times that a scatterer at this point would produce on all 36 paths (figure, panels a to c).
RAPID-W gives a second map from the paths whose signal changed (panel d). Both maps are standardised
and added, with 80 % weight on the TOF score and 20 % on RAPID-W (panel e). The weight was chosen by
leaving one damage out; the same value was chosen in 27 of the 28 folds.

![Method](experiments/phase6/media/fig1_method.png)

A particle filter then searches for the damage position on the fused score (panel f). It starts with
4000 random positions and narrows the time tolerance in five stages from 60 to 10 us. In each stage
the positions that fit many paths are kept and moved a little, so the cloud of hypotheses shrinks from
about 20 cm to 2 cm.

![Particle filter](experiments/phase6/media/gif2_particle_filter.gif)

The velocity is the isotropic fit of the Phase 3 refit (1166 m/s). Letting each hypothesis also choose its own
velocity curve does not find the right velocity: the score prefers about 6 % higher velocities because
of the leftover of the direct wave, and the preferred value depends on where the echo window starts.
Scoring only separate peaks of the echo signal removes this bias but loses most of the position
information (mean error 14 to 16 cm), because the useful part of the signal comes right after the
direct wave on paths that pass close to the damage.

## Results

Localisation error on the 28 damages of OGW dataset 1 at 40 kHz. The interval is a 90 % bootstrap
interval of the mean; p is a two-sided sign-flip permutation test of the paired difference to the last
row.

| Method | Mean (90 % interval) | Median | Within 3 cm | p |
|---|---|---|---|---|
| RAPID-W, fixed baseline | 10.5 cm (7.4 to 13.7) | 6.6 cm | 12 | 0.002 |
| RAPID-W, closest healthy baseline (OBS) | 9.5 cm (6.7 to 12.5) | 8.2 cm | 12 | 0.002 |
| TOF method of the thesis (corrected time base) | 5.9 cm (4.6 to 7.4) | 5.0 cm | 8 | 0.010 |
| TOF map (Phase 4) | 5.9 cm (4.2 to 7.8) | 3.7 cm | 13 | 0.026 |
| Particle filter, TOF score (Phase 5) | 4.2 cm (3.5 to 4.9) | 3.8 cm | 7 | 0.44 |
| Fused map (Phase 6) | 3.7 cm (2.7 to 4.9) | 2.2 cm | 18 | 0.98 |
| Particle filter, TOF score and RAPID-W (Phase 6) | 3.7 cm (2.8 to 4.7) | 2.6 cm | 17 | |

All settings of the last two rows are chosen without the test damage (leave one damage out). For the
fused filter this gives a = 0.2 in 27 folds and a = 0.4 for D20, whose error then rises from 0.5 to
9.2 cm; with a = 0.2 for all damages the mean would be 3.4 cm. The fused filter is clearly better than
RAPID-W and the TOF method of the thesis. Against the Phase 5 filter it has more damages within 3 cm
(17 against 7) and is better on 16 damages and worse on 7, but the difference in mean error is not
significant (90 % interval of the difference -1.3 to +0.5 cm). The edge weight of the Phase 5 filter was
chosen after looking at the errors, so its row is slightly optimistic. The largest errors remain for
damages close to the left plate edge (D4 13 cm, D17 11 cm).

![Results](experiments/phase6/media/fig2_results.png)

Estimates for every damage are in `experiments/phase6/media/fig3_gallery.png`. Two more animations show
how the TOF map builds up path by path (`gif1_bands.gif`) and how the fused map changes with the share
of RAPID-W (`gif3_fusion_share.gif`).

### Uncertainty

The fused map F is turned into a probability map p(x), proportional to exp(F(x) / T). The temperature
T is fitted by maximum likelihood of the true positions, leaving one damage out (T = 0.15 to 0.16 in
all folds). The highest-probability region that holds 90 % of p contains the true position for 24 of
the 28 damages, the 50 % region for 16; with 28 damages, 22 to 28 and 10 to 18 are within the range
expected by chance. The 90 % regions have a mean area equal to a circle of 6.0 cm radius. A circle of
the same radius around every estimate, calibrated in the same way, needs 10.6 cm for 26 of 28. The final
particle cloud of the filter is overconfident: its 50 % region contains 7 of the 28 damages. The size
of the region does not rank the errors (rank correlation 0.05), and no simple label-free measure was
found that does (best 0.25). The four damages outside the 90 % region are D4 and D17 at the left edge,
and D21 and D23, which the filter places within 3 cm but the map does not. The fusion weight was chosen
on the same 28 damages, so the coverage is slightly optimistic.

![Uncertainty](experiments/phase7/results/phase7_uncertainty.png)

### Ablations

Each variant of the fused filter changes one thing against the Phase 6 filter (a = 0.2, mean 3.42 cm):

| Variant | Mean | Change (90 % interval) | p |
|---|---|---|---|
| No RAPID-W (a = 0) | 5.71 cm | +2.29 (+1.0 to +3.8) | 0.001 |
| RAPID-W only (a = 1) | 8.79 cm | +5.37 (+3.0 to +8.0) | 0.001 |
| RAPID-W with fixed baseline | 3.56 cm | +0.13 (-0.3 to +0.6) | 0.72 |
| No healthy reference in the echo score | 3.52 cm | +0.10 (-0.1 to +0.3) | 0.67 |
| Velocity M2 (Bayesian Mindlin) | 4.85 cm | +1.43 (+0.2 to +2.8) | 0.09 |
| Velocity M3 (PINN) | 4.78 cm | +1.36 (+0.3 to +2.6) | 0.07 |
| 1000 particles instead of 4000 | 3.36 cm | -0.06 (-0.1 to 0.0) | 0.06 |
| 3 stages instead of 5 (60, 25, 10 us) | 4.15 cm | +0.73 (+0.2 to +1.3) | 0.03 |

The fusion with RAPID-W is the part that matters most. The direction-dependent velocity models do not
help at 40 kHz: with M2 or M3 the median stays about the same, but a few damages get large errors.
With three other random seeds the mean is 3.40 to 3.42 cm, and the error of a damage changes by
0.06 cm on average. With the settings chosen per fold, the 90 % region of the Phase 7 posterior contains
24 of the 28 damages (mean radius 5.9 cm). The full tables are in `experiments/phase8/results/tables.md`.

![Evaluation](experiments/phase8/results/phase8_evaluation.png)

### Report layer

For each damage, a report with the sections Location, Confidence, Evidence and Caveats is written from
facts computed without the labels (estimate, 90 % region, nearest edge and transducer, strongest paths,
warnings) and up to 6 passages of the phase reports found with BM25. The local model qwen2.5:14b
(Ollama) writes the text and cites the passages; a fixed template is the baseline. A checker requires
every number to appear in the facts or a cited passage, and sends failing reports back for at most two
rewrites. Over the 28 damages, 19 first drafts and 24 final reports have only grounded numbers (template
28), no warning is missed and no citation is invalid. The remaining errors are a word-count line in
three reports and a derived percentage in one. The checker tests numbers, not wording.

![Reports](experiments/phase9/results/phase9_reports.png)

### Other frequencies

All results above are for 40 kHz. The same chain was run at 60, 80, 100 and 120 kHz with every
setting frozen at its 40 kHz value; only the velocity fit on the direct waves, the matched filter and
the noise floor were recomputed. The fused particle filter then has a mean error of 6.6, 13.9, 12.2 and
25.6 cm. The main cause is the velocity fit: above 60 kHz the direct-wave peaks give 913 to 1025 m/s,
and at 120 kHz the fit locks onto the S0 mode (1882 m/s), while the echoes are fitted best at about
1225 to 1275 m/s at all frequencies. With that velocity, chosen using the true positions and therefore
only a check, the grid fusion reaches 4.5 cm at 80 kHz. RAPID-W alone also gets worse with frequency
(9.5 cm at 40 kHz, 13 to 24 cm above). The method is therefore evaluated at 40 kHz only; a velocity rule
that works at higher frequencies without labels is left open.

![Frequency test](experiments/frequencies/results/frequencies.png)

## Data

Open Guided Waves (OGW) dataset 1 (Open Source), CFRP plate with 12 transducers, healthy baselines and 28 damage
positions. The code expects the arrays prepared by RAPID-W; pass the folder with `--data-dir` or set
`RAPIDW_DATA_DIR`.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
```

This installs [RAPID-W](https://github.com/abbassi95/RAPID-W), which is used for data loading, the
transducer geometry and as the baseline method. For a local copy of RAPID-W, install it first with
`pip install -e ..\RAPID-W`.

## Reproducing Phases 5 to 9

Phases 5 and 6 use the results of Phases 3 and 4, so run those first (see their reports). Then:

```powershell
$env:RAPIDW_DATA_DIR = "path\to\data"
$env:PYTHONPATH = "experiments/phase5;experiments/phase6"
.venv\Scripts\python experiments\phase5\healthy_z.py
.venv\Scripts\python experiments\phase5\run_pf.py --ref mean
.venv\Scripts\python experiments\phase6\fusion.py
.venv\Scripts\python experiments\phase6\pf_fusion.py
.venv\Scripts\python experiments\phase6\make_media.py
```

The particle filter takes about 7 s per damage.

Phase 7 (after Phase 6):

```powershell
.venv\Scripts\python experiments\phase7\uncertainty.py
.venv\Scripts\python experiments\phase7\plot_phase7.py
```

Phase 8 (after Phase 7; the ablations run the filter 12 times):

```powershell
.venv\Scripts\python experiments\phase8\ablations.py --tag full
.venv\Scripts\python experiments\phase8\ablations.py --tag nested_d20 --a 0.4 --damages 19
```

The other variants are listed at the top of `ablations.py` (tags no_rapidw, rapidw_only, rapidw_fixed,
no_ref, vel_M2, vel_M3, n1000, stages3, seed1, seed2). Then:

```powershell
$env:PYTHONPATH = "experiments/phase7"
.venv\Scripts\python experiments\phase8\evaluate.py
.venv\Scripts\python experiments\phase8\plot_phase8.py
```

Phase 9 (after Phase 8; needs Ollama with qwen2.5:14b, or use `--backend template`):

```powershell
.venv\Scripts\python experiments\phase9\facts.py
.venv\Scripts\python experiments\phase9\report.py --backend both
.venv\Scripts\python experiments\phase9\plot_phase9.py
```

The frequency test (after Phase 6):

```powershell
$env:PYTHONPATH = "experiments/phase5;experiments/phase6;experiments/frequencies"
foreach ($f in 40, 60, 80, 100, 120) { .venv\Scripts\python experiments\frequencies\run_frequency.py --freq $f }
foreach ($f in 60, 80, 100, 120) { .venv\Scripts\python experiments\frequencies\run_frequency.py --freq $f --velocity-40 }
foreach ($f in 40, 60, 80, 100, 120) { .venv\Scripts\python experiments\frequencies\velocity_scan.py --freq $f }
.venv\Scripts\python experiments\frequencies\plot_frequencies.py
```

## Related work

- A. Abbassi, RAPID-W: weighted correction of the RAPID algorithm, EWSHM 2024.
- A. Abbassi, doctoral thesis, 2025 (TOF localisation with a constant velocity).

## License

MIT, see `LICENSE`.
