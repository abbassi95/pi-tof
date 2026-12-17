# pi-tof

Damage localisation with guided waves in composite plates, from the time of flight (TOF) of the waves
scattered at the damage. The velocity of the A0 wave depends on the propagation direction; it is
modelled with Mindlin plate theory, fitted to the arrival times of the direct waves, and compared with
a physics-informed neural network (PINN). A particle filter searches for the damage position on the
TOF score, and the score is combined with the RAPID-W map. The fused map is turned into a calibrated
probability map of the damage position. A report layer that describes the result in text is planned.

This is work in progress. The experiments are in `experiments/`, one folder per phase. Phases 0 to 4
have a report (`PHASEn.md`); Phases 5 to 7 are summarised below.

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
| 8 | Evaluation (significance tests, ablations) | planned |
| 9 | Report layer (retrieval and language model) | planned |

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

Localisation error on the 28 damages of OGW dataset 1 at 40 kHz:

| Method | Mean | Median | Within 3 cm |
|---|---|---|---|
| RAPID-W (closest healthy baseline) | 9.5 cm | 8.2 cm | 12 |
| TOF method of the thesis (corrected time base) | 5.9 cm | 5.0 cm | 8 |
| TOF map (Phase 4) | 5.9 cm | 3.7 cm | 13 |
| Particle filter, TOF score (Phase 5) | 4.2 cm | 3.8 cm | 7 |
| Particle filter, TOF score and RAPID-W (Phase 6) | 3.4 cm | 2.5 cm | 18 |

Against the Phase 5 filter, the fused filter is better on 16 damages and worse on 6; the 90 % bootstrap
interval of the difference in mean error is -1.4 to -0.05 cm. Against the TOF method of the thesis it
is -3.9 to -1.1 cm. The edge weight of the Phase 5 filter was chosen after looking at the errors, so its
row is slightly optimistic. The largest errors remain for damages close to the left plate edge (D4
13 cm, D17 11 cm). The size of the final particle cloud does not yet predict the error (correlation
0.16), so it is not used as an uncertainty (see below).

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

## Reproducing Phases 5 to 7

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
