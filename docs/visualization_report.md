# Report on the figures and animations

What was drawn, how it was inspected, and what is still open. The comparison of the numbers is in
[scientific_consistency.md](scientific_consistency.md).

## Style

There are two themes. Figures use a white background, 180 mm width, text of 5.8 to 9 pt (7.5 pt normally) in Source Sans
and embedded fonts. Animations use a dark background. A colour has the same meaning everywhere: blue for time of flight,
amber for RAPID-W, violet for the fusion, green for an estimate, red for the true position. Red and green are hard to
separate for some readers, so the true position is always a cross and the estimate always a ring. The colour maps run
through one hue with evenly changing lightness; a test checks this.

## Structure of the code

| Part | Content |
|---|---|
| `colors.py`, `style.py` | themes, colour maps, fonts, sizes |
| `data.py` | access to results, signals, maps and filter states, computed with the functions of the experiments |
| `geometry.py`, `plotting.py`, `export.py` | plate and camera, shared drawing functions, file output |
| `waves.py`, `surface.py` | calculated wave field and its shaded picture |
| `animation_utils.py` | films, parallel rendering, encoding, contact sheets |
| `figures/`, `animations/` | one function or class for each figure or film |
| `render_all.py` | command line |

An animation is drawn as a function of time without memory. Parts of it are therefore rendered in parallel, and a
single frame can be repeated for inspection.

## Inspection of the figures

All 14 figures were rendered and looked at. Found and corrected:

| Figure | Problem | Correction |
|---|---|---|
| 1 | dimension label next to an axis label | panels moved |
| 1b | muddy colours and gaps in the oblique surface; claim about the stiffness not supported | own renderer; text now gives the direction of the higher velocity |
| 2, 3, 5 | legends over data | legends moved above the panels |
| 4 | model colours equal to those of TOF and RAPID-W | separate colours and markers |
| 7 | formula and notes cut off at the right edge | maps and panels made smaller |
| 8 | legend over the largest error in panel c | legend moved above the panel |
| 9 | legend and colour bar over the last row | more space below the maps |
| 10 | labels D4, D21 and D23 overlapped | axis extended, labels shifted |
| 12 | annotation crossed by a curve | annotation moved |
| 13 | text too long for the page | shortened to three of the four sections, stated in the figure |

## Inspection of the animations

For every animation, 8 to 12 frames of the first version were looked at, then single frames in higher resolution after each change, and frames of the
finished GIF. Found and corrected:

| Animation | Problem | Correction |
|---|---|---|
| Overview | particles shifted by half a plate, scattered wave stronger than the incident one, bands invisible for the first paths, text over text | positions corrected, scatterer weaker, colour range follows the partial sum, layout changed |
| Guided wave | axis label over the footnote; GIF of 18 MB | layout changed; GIF with 800 pixels and 10 frames per second |
| Particle filter | map too bright behind the particles; text said that the error did not fall | map darker; text now says that it fell in the first stage only |
| Fusion | headline too wide, labels over dots | shorter, moved |
| Uncertainty | gap at the right and upper edge of the plate | last cells repeated up to 50 cm |
| All damages | legend over the largest error | moved |

Loops: the overview returns to its first picture, the others fade to it during the last half second.

## Files

| Animation | Length | MP4 | GIF |
|---|---|---|---|
| `pi_tof_hero` | 18 s | 4.6 MB | 7.5 MB |
| `wave_propagation` | 12.5 s | 4.6 MB | 6.5 MB |
| `tof_reconstruction` | 18 s | 2.1 MB | 4.4 MB |
| `particle_filter` | 20.5 s | 5.9 MB | 5.8 MB |
| `fusion` | 16 s | 0.8 MB | 1.4 MB |
| `uncertainty` | 17.5 s | 1.3 MB | 3.9 MB |
| `all_damages` | 19 s | 1.7 MB | 3.3 MB |

The videos are H.264 with 1920 x 1080 pixels and 30 frames per second. The GIFs are 1000 pixels wide with about 14
frames per second, the one of the wave field 800 pixels with 10. The README loads one GIF; the others are linked.

New: `visualization/`, `assets/`, `docs/`, `tests/`, `.github/workflows/tests.yml`, `CITATION.cff`. Changed: `README.md`,
`pyproject.toml` (optional dependencies, test and lint settings), `.gitignore`. The files in `experiments/` and their
figures and GIFs were not changed.

## Tests

With the measurements and arrays all 55 tests pass. In a copy that contains only the files of the repository 45 pass and 10 are
skipped because they need the arrays.

## Not done or not verified

- The CI workflow has not run yet, because nothing was pushed.
- The installation from GitHub in a new environment was not tried; the tests ran with a local copy of RAPID-W.
- The figures that show signals, maps or particles cannot be drawn from the repository alone. The licence of the
  measurement arrays has to be clarified before example data can be added.
- The wave field is an illustration. It was compared with the fitted group velocities and the arrival of the direct
  wave, not with a measured wave field, because the data set contains signals at the transducers only.
