# How much of a room can a laptop webcam recover from an eye?

**Proposal · Four-week pilot · Apple M1 Pro, 16 GB · No new hardware for the pilot**

Build a low-resolution map of the directions and colours of large objects reflected in one eye. Test whether combining frames reveals more of the room than the best single frame. Attempt depth only if changes in viewpoint produce measurable parallax. The main deliverable is a viewer with a confidence mask and a measured limit on recoverable detail.

## Why start here?

The strongest evidence comes from the project's own data. The nine retained Capture 1 fits in `data/b0_dl/capture_1_b0` have major-axis diameters of about **180–189 pixels**. The [existing demo](Eye%20reflection%20demo/Live%20reflection.html) enlarges its sample, so use the pose files for this comparison.

For a hypothetical 1920-pixel-wide camera with 70° horizontal field of view, focal length is approximately 1,371 pixels. At 50 cm, an 11 mm iris spans about **30 pixels**. A centred object covering 30° spans only **about 5.6 pixels** in the reflection. At 10° it spans **1.9 pixels**. These estimates use a frontal spherical mirror with radius 7.8 mm, where target width in pixels is approximately 2 × focal length × radius × sin(full target angle / 4) / distance. Real focus, eye pose, image processing and glare can reduce usable detail. Measure the actual stream and iris before drawing conclusions.

[Alzayer et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Alzayer_Seeing_the_World_through_Your_Eyes_CVPR_2024_paper.pdf#page=7) obtained 3D results with 5–15 deliberate viewpoints, RAW photography and denoising. They identify video resolution, compression and motion blur as unresolved issues. [Nishino and Nayar](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf) explain why angular resolution varies across a corneal image.

## Four directions worth testing

| Direction | Feasibility on this laptop | What a successful result establishes |
|---|---|---|
| Controlled display reflections | High for a pilot | Whether a known bright region can be located in the cornea. The screen supplies a calibration signal. |
| Passive single-frame mapping | Moderate for large bright objects | Whether an unknown external target can be localized with the laptop display dark. |
| Burst fusion and iris separation | Promising for noise reduction, uncertain for extra detail | Whether independent frames improve external target recovery beyond the best single exposure. |
| Multi-view 3D | Low confidence with a built-in webcam | Whether nearby and distant objects move differently across views and whether a 3D model predicts unseen views better than a flat map. |

**Recommended path** — use the display as a diagnostic, make passive burst recovery the central experiment, then test depth with two known objects. Skip generative enhancement in the evaluation because plausible details can be invented.

## What the existing code can compute

I ran [the fusion script](Eye%20reflection%20demo/fuse_reflections.py) on the M1 Pro with OpenCV 4.11. One run took **1.32 seconds** including startup and output files. It used six of nine pre-flattened views, including the reference. Capture, pose fitting and unwarping are excluded.

I also reduced each 512 × 512 flattened view to a smaller square and enlarged it back before running the same matching and confidence checks.

| Intermediate width in pixels | 512 | 128 | 80 | 48 | 32 | 24 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Accepted candidates out of 8 | 5 | 5 | 6 | 6 | 3 | 2 | 0 |

This stress test measures matcher acceptance on one scene. A match can be wrong. The widths refer to the rendered scene grid, distinct from the iris diameter. Downsampling omits real webcam noise, blur and tracking errors. The result motivates testing geometry-guided alignment before relying on feature matches. Reproduce from the project root with the local Capture 1 data and Python environment containing OpenCV, NumPy and Pillow.

```sh
/opt/anaconda3/bin/python "Eye reflection demo/probe_registration.py" --data data
```

A 24-frame burst of 48 × 48 RGB float crops needs about **0.63 MiB** for those samples. A simple 20-iteration bilinear forward/backprojection takes about **8.85 million interpolation taps per channel**, before alignment, blur and masking. That supports local prototyping. Real-time throughput still needs measurement.

The project's `data/real_dl/train_log.txt` records **24 min 8 s** for the prior 30,000-step Capture 1 run with the project's fits. The GPU model and peak memory are unverified. The [bundled implementation](eyenerf/README.md) requires CUDA and tiny-cuda-nn, so plan on a separate NVIDIA machine for that code. Start with 500 steps and measure peak VRAM and time per step. Budget two GPU-hours for initial trials, including checkpoints and evaluation, then reassess. At the old speed three full runs would take about 72 training minutes. Multiply actual billed hours by the provider's hourly rate. No GPU rental is needed to decide whether the webcam signal is useful.

## Experiment and decision points

The thresholds below are proposed engineering targets for this pilot. They have no claim to universal validity.

**Week 1 — Measure visibility.** Extend the viewer to retain short bursts with native crop offsets, timestamps, stream dimensions and exposure metadata where available. Use a fixed laptop, one consenting participant, two distances and steady diffuse lighting. Record a normal seated distance and the nearest sharp distance. Alternate dark and bright halves of the display in random order, holding each until exposure settles. Compare corneal changes with an adjacent skin patch to catch global brightness cues. [ScreenGlint](https://doi.org/10.1145/3025453.3025794) provides a precedent for measuring display glints with a front camera.

**Week 2 — Recover the external scene.** Dim the display. Place a large coloured card to the observer's left, right or outside the scene. Keep gaze fixed and randomize positions. Use a development session to fix settings, then two separate test sessions with 10 bursts per class per distance per session. Have a blinded reviewer classify shuffled outputs using only the reflection. Score each distance separately. A practical target is **at least 45/60 correct with at most 2/20 false detections on blank trials**. Report both sessions and a three-class confusion matrix. If only the close distance works, describe the result as close-range recovery. If neither works, test a sharper phone still as a diagnostic and report the webcam limit.

**Week 3 — Test whether more frames help.** Use 24-frame bursts. Reject blinks and clipped regions, estimate eye motion, then refine alignment on the reflected target. Compare a preselected sharp frame, native-grid averaging and robust fusion on the same trials. Align iris texture separately and subtract a temporal template only when reflections move relative to the iris. Try 2× reconstruction only where fractional shifts cover both axes. Follow [Wronski et al.](https://arxiv.org/abs/1905.03277) for burst alignment and [Farsiu et al.](https://people.duke.edu/~sf59/srfinal.pdf) for robust reconstruction. Require a 10 percentage point gain over single frames or a 20% reduction in median target-position error on paired visible trials without extra blank detections. Confirm new detail against a known target and independent burst halves. Duplicate-frame controls should reveal no extra detail.

**Week 4 — Test depth before training.** Place two differently coloured targets at measured near and far distances. Record 12 paused head positions with a fixed camera and stable gaze. Preserve calibration and full-frame coordinates. Use repeated stationary captures to estimate registration noise. Require relative near/far displacement above three times that noise with consistent depth order on a second sweep. If it passes, hold out three viewpoints and compare projected target positions from triangulation, a flat map and optionally the neural model. Keep the 3D claim only if it improves held-out prediction and recovers the known depth order. Otherwise deliver the validated 2D map and resolution study.

Keep captures local, obtain consent for volunteer data, and use public data for remote GPU tests unless participants explicitly agree to off-device processing. A one-person pilot establishes feasibility for that setup. Additional participants and lighting conditions are needed to generalize.
