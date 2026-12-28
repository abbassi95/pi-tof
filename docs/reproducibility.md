# Reproducing the results

All commands are run from the root of the repository. `python` stands for `.venv\Scripts\python`. The scripts write to
the `results/` folder of their phase. JSON summaries and figures are stored in the repository; the arrays (`.npz`) are
not, because they are derived from the measurements. The figures and animations that show signals, maps or particles
need these arrays.

## Data

Prepare the arrays of OGW dataset 1 as described in the
[data notes of RAPID-W](https://github.com/abbassi95/RAPID-W/blob/main/docs/DATA.md) and set the folder once:

```powershell
$env:RAPIDW_DATA_DIR = "path\to\data"
```

Phase 1 needs the raw healthy signals (`all_X_healthy.npy`). Scripts with the option `--data-dir` accept the folder
directly.

## Phases 0 to 4: velocity and TOF map

```powershell
$env:PYTHONPATH = "experiments/phase1;experiments/phase2;experiments/phase3;experiments/phase4"
python experiments\phase0\phase0_diagnosis.py
python experiments\phase1\phase1_arrival_times.py
python experiments\phase2\phase2_velocity.py
python experiments\phase3\phase3_echo.py
python experiments\phase3\velocity_refit.py
python experiments\phase4\phase4_tof_map.py
```

Phase 2 takes about 45 minutes and the refit of Phase 3 about 50 minutes with its cross-validation
(`velocity_refit.py --no-cv` skips it).

## Phases 5 and 6: particle filter and fusion

```powershell
$env:PYTHONPATH = "experiments/phase5;experiments/phase6"
python experiments\phase5\healthy_z.py
python experiments\phase5\run_pf.py --ref mean
python experiments\phase6\fusion.py
python experiments\phase6\pf_fusion.py
```

The particle filter takes about 7 s per damage.

## Phases 7 and 8: uncertainty, held-out evaluation, ablations

```powershell
python experiments\phase7\uncertainty.py
$env:PYTHONPATH = "experiments/phase5;experiments/phase6"
python experiments\phase8\ablations.py --tag full
python experiments\phase8\ablations.py --tag nested_d20 --a 0.4 --damages 19
python experiments\phase8\ablations.py --tag no_rapidw --a 0
python experiments\phase8\ablations.py --tag rapidw_only --a 1
python experiments\phase8\ablations.py --tag rapidw_fixed --rapidw fixed
python experiments\phase8\ablations.py --tag no_ref --ref none
python experiments\phase8\ablations.py --tag vel_M2 --velocity M2
python experiments\phase8\ablations.py --tag vel_M3 --velocity M3
python experiments\phase8\ablations.py --tag n1000 --n 1000
python experiments\phase8\ablations.py --tag stages3 --stages 60,25,10
python experiments\phase8\ablations.py --tag seed1 --seed-offset 1
python experiments\phase8\ablations.py --tag seed2 --seed-offset 2
$env:PYTHONPATH = "experiments/phase7"
python experiments\phase8\evaluate.py
```

`phase8/results/evaluation.json` contains the values of the README and of figures 8, 10 and 11.

## Phase 9: reports

Needs a local [Ollama](https://ollama.com) server with the model `qwen2.5:14b`. `--backend template` works without it.

```powershell
python experiments\phase9\facts.py
python experiments\phase9\report.py --backend both
```

## Other frequencies

```powershell
$env:PYTHONPATH = "experiments/phase5;experiments/phase6;experiments/frequencies"
foreach ($f in 40, 60, 80, 100, 120) { python experiments\frequencies\run_frequency.py --freq $f }
foreach ($f in 60, 80, 100, 120) { python experiments\frequencies\run_frequency.py --freq $f --velocity-40 }
foreach ($f in 40, 60, 80, 100, 120) { python experiments\frequencies\velocity_scan.py --freq $f }
```

## Figures and animations

| Command | Output |
|---|---|
| `python -m visualization.render_all --figures` | `assets/figures/` as PNG (300 dpi), PDF and SVG |
| `python -m visualization.render_all --animations` | `assets/videos/`, `assets/animations/`, `assets/thumbnails/` |
| `python -m visualization.render_all --all` | both |
| `python -m visualization.render_all --preview` | both in low resolution, in `assets/preview/` (not versioned) |
| `python -m visualization.render_all --sheets` | contact sheets of the animations, in `assets/preview/sheets/` |
| `python -m visualization.render_all --only fig07_fusion particle_filter` | selected ones, names with `--list` |

`--workers` sets the number of parallel processes. Without the arrays or the measurements the affected figures are
skipped with a message. On the first run the particle filter is repeated for the 28 damages (about 4 minutes); its states are kept in
`visualization/.cache/`. The same versions of the packages give the same files.

The plots of the experiments themselves (`plot_phaseN.py`, `phase6/make_media.py`) are unchanged and still write to
their own folders.
