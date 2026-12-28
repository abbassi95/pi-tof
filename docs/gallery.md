# Gallery

All figures and animations are drawn by `python -m visualization.render_all`, see
[reproducibility.md](reproducibility.md). Every figure is available as PNG, PDF and SVG. Errors are those of the final
method with the settings chosen without the shown damage, unless a caption says otherwise.

## Animations

Click a picture to open the video (1920 x 1080, 30 frames per second).

| | |
|---|---|
| [![Overview: estimate and true position of D15 on the plate](../assets/thumbnails/pi_tof_hero.png)](../assets/videos/pi_tof_hero.mp4) | Overview. The whole method for damage D15: wave, travel times, RAPID-W, particles, estimate. The wave on the plate is calculated, the signals are measured. [GIF](../assets/animations/pi_tof_hero.gif) |
| [![Calculated wave field with the scattered wave](../assets/thumbnails/wave_propagation.png)](../assets/videos/wave_propagation.mp4) | Guided wave. Calculated A0 wave with direction-dependent velocity, reflections at the edges and a scatterer at D15, and the calculated signals of six sensors. The scattered wave is exaggerated. [GIF](../assets/animations/wave_propagation.gif) |
| [![Sum of the bands after some of the paths](../assets/thumbnails/tof_reconstruction.png)](../assets/videos/tof_reconstruction.mp4) | TOF map. One travel time gives one ellipse, one echo signal gives a band, 36 bands give the map. The colour range follows each partial sum. [GIF](../assets/animations/tof_reconstruction.gif) |
| [![Particles on the fused score at 25 µs](../assets/thumbnails/particle_filter.png)](../assets/videos/particle_filter.mp4) | Particle filter. The stored states of the filter for D15 with their weights, next to the size of the cloud and the error. States are crossfaded. [GIF](../assets/animations/particle_filter.gif) |
| [![Maps of D15 and D18 with the error curve](../assets/thumbnails/fusion.png)](../assets/videos/fusion.mp4) | Fusion. The share of RAPID-W changes from 0 to 1 and back to 0.2. D15 gains from RAPID-W, D18 loses. Errors are those of the maximum of the map (time width 25 µs for all). [GIF](../assets/animations/fusion.gif) |
| [![Probability map with its 50 and 90 % regions](../assets/thumbnails/uncertainty.png)](../assets/videos/uncertainty.mp4) | Uncertainty. The temperature is fitted on the other 27 damages, then regions of rising probability are drawn and compared with the true positions. [GIF](../assets/animations/uncertainty.gif) |
| [![All true and estimated positions with the error of each damage](../assets/thumbnails/all_damages.png)](../assets/videos/all_damages.mp4) | All damages. The result for the 28 damages one after the other. They are separate measurements. [GIF](../assets/animations/all_damages.gif) |

## Figures

### Experimental setup

![Experimental setup](../assets/figures/png/fig01_setup.png)

*Plate, transducers, paths and damage positions to scale, the excitation signal and the ply layup.* [PDF](../assets/figures/pdf/fig01_setup.pdf), [SVG](../assets/figures/svg/fig01_setup.svg)

### Wave and travel path

![Wave and travel path](../assets/figures/png/fig01b_setup_oblique.png)

*Calculated wave field at one instant with the direct and the scattered path. Heights and plate thickness are exaggerated, the strength of the scattered wave is chosen for the drawing.* [PDF](../assets/figures/pdf/fig01b_setup_oblique.pdf), [SVG](../assets/figures/svg/fig01b_setup_oblique.svg)

### Processing chain

![Processing chain](../assets/figures/png/fig02_pipeline.png)

*From the measured signals of D15 to its estimate.* [PDF](../assets/figures/pdf/fig02_pipeline.pdf), [SVG](../assets/figures/svg/fig02_pipeline.svg)

### Echo signal

![Echo signal](../assets/figures/png/fig03_signal_processing.png)

*One path of D15: measurement and healthy reference, their difference, the envelope with the noise level, and the echo signal with the predicted arrival time.* [PDF](../assets/figures/pdf/fig03_signal_processing.pdf), [SVG](../assets/figures/svg/fig03_signal_processing.svg)

### Velocity models

![Velocity models](../assets/figures/png/fig04_velocity.png)

*Group velocity of the A0 wave against direction, the refit used for the echoes, errors of held-out arrival times, and the localisation errors with each model.* [PDF](../assets/figures/pdf/fig04_velocity.pdf), [SVG](../assets/figures/svg/fig04_velocity.svg)

### From bands to the map

![From bands to the map](../assets/figures/png/fig05_reconstruction.png)

*Bands of single paths, the TOF map, RAPID-W and the fused map for D15.* [PDF](../assets/figures/pdf/fig05_reconstruction.pdf), [SVG](../assets/figures/svg/fig05_reconstruction.svg)

### Particle filter

![Particle filter](../assets/figures/png/fig06_particle_filter.png)

*Particles of D15 after each stage on the score with the time tolerance of the stage. The cloud shrinks, the error does not follow.* [PDF](../assets/figures/pdf/fig06_particle_filter.pdf), [SVG](../assets/figures/svg/fig06_particle_filter.svg)

### Fusion

![Fusion](../assets/figures/png/fig07_fusion.png)

*Maps of D15 and the error of the fused map for all shares of RAPID-W. The values belong to the maximum of the map.* [PDF](../assets/figures/pdf/fig07_fusion.pdf), [SVG](../assets/figures/svg/fig07_fusion.svg)

### Comparison of the methods

![Comparison of the methods](../assets/figures/png/fig08_benchmark.png)

*Errors of the 28 damages for eight variants. The settings of each row were chosen as written below its values. p: paired sign-flip test against the final method.* [PDF](../assets/figures/pdf/fig08_benchmark.pdf), [SVG](../assets/figures/svg/fig08_benchmark.svg)

### All damages

![All damages](../assets/figures/png/fig09_gallery.png)

*Fused score, final particles, estimate and true position. The colour range is the same in all maps.* [PDF](../assets/figures/pdf/fig09_gallery.pdf), [SVG](../assets/figures/svg/fig09_gallery.svg)

### Uncertainty

![Uncertainty](../assets/figures/png/fig10_uncertainty.png)

*Probability maps of D21, D15 and D4, reliability of the regions, and their size against the error.* [PDF](../assets/figures/pdf/fig10_uncertainty.pdf), [SVG](../assets/figures/svg/fig10_uncertainty.svg)

### Ablations

![Ablations](../assets/figures/png/fig11_ablation.png)

*Change of the error when one part of the filter is changed. Reference: weight 0.2 for all damages.* [PDF](../assets/figures/pdf/fig11_ablation.pdf), [SVG](../assets/figures/svg/fig11_ablation.svg)

### Other frequencies

![Other frequencies](../assets/figures/png/fig12_frequency.png)

*All settings except the velocity fit are kept from 40 kHz. The dashed velocity in panel b was found with the true positions and is only a check.* [PDF](../assets/figures/pdf/fig12_frequency.pdf), [SVG](../assets/figures/svg/fig12_frequency.svg)

### Report layer

![Report layer](../assets/figures/png/fig13_report_layer.png)

*Facts, passages and generated report for D15, and the result of the checks over all 28 reports.* [PDF](../assets/figures/pdf/fig13_report_layer.pdf), [SVG](../assets/figures/svg/fig13_report_layer.svg)
