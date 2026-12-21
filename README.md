# Reconstructing a scene from a laptop webcam eye reflection

[Start the live webcam viewer](restoration/LIVE.md) for automatic iris tracking, a flat preview and 12-frame burst capture.

[Try the four-panel Real-ESRGAN and ControlNet demo](restoration/SEMANTIC.md) with local or optional vision-guided prompts.

For a clearer preview, turn on **AI restoration** and **Boost contrast** in the viewer. See the [GPU and training guide](restoration/README.md) for optional diffusion, sample outputs and retraining.

Start with one measurable question. Can someone looking only at the flattened reflection tell where a large object was placed?

## Capture one view

Open [Live reflection.html](Eye%20reflection%20demo/Live%20reflection.html) locally in Chrome. If camera access is unavailable from a local file, run this from the project root and open [the local viewer](http://127.0.0.1:8000/Live%20reflection.html).

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory "Eye reflection demo"
```

1. Put a large, well-lit coloured card beside the laptop screen, facing you. Dim the display if its reflection dominates. Use diffuse light and avoid shining a light into your eye.
2. Choose **Use webcam** and allow camera access. Look toward the lens and move closer until the iris starts to blur, then back up until it looks sharp. Record the stream dimensions. Click the centre of one iris. The camera stops and the viewer keeps a square crop at the stream's pixel scale.
3. Drag from the iris centre to its outer edge, where it meets the white of the eye. Use the left or right edge if the lids cover the top. Adjust with arrow keys and +/−. Note the diameter shown under the recovered scene.
4. Use **Save eye crop** for the unmarked input and **Save PNG** for the flattened view. The two filenames share a timestamp. Keep captures private and get consent before recording anyone else.

The viewer uses a manually marked circle and a front-facing cornea approximation. It samples a portion of the iris into a 512 × 512 image. For example, a 40-pixel iris at the default centred 70° field of view supplies only about 17 pixels across the middle of that output. Enlarging the output cannot recover missing detail. The browser requests up to a 4K target, and the camera or driver may scale the delivered image.

## Test the webcam before training

- Try normal sitting distance and the closest sharp distance. At each distance, take five captures each with the card on your left, on your right, and absent. Shuffle the order and use the same eye, lighting, gaze, field of view and background. Leave enhancements off and avoid manually centring the target.
- Record the capture ID, distance, iris diameter, target position and approximate target width in the original crop. Count an invisible target as a failed observation. Take a direct reference photo from near the eye position for each arrangement.
- Shuffle the flattened views and have a reviewer who cannot see the labels predict left, right or absent. Define left from the seated person's perspective. Check orientation once with a separate practice shot. Report correct guesses out of 15 per distance and false positives on the five blank trials. Random guessing averages five correct. Repeat promising results in a fresh session.
- If the target disappears even at the closest sharp distance, repeat with a high-resolution phone still in **Open photo**. This gives a comparison for the webcam's focus and sampling limits.

## From one view to 3D

1. **Check the existing baseline.** The [course report](Course%20report/main.tex) describes the public Capture 1 experiment. Use it to check geometry and training separately from webcam quality.
2. **Try fusion first.** Keep the scene and camera fixed. Capture a short series with minimal movement and compare aligned averages with the sharpest single frame. [The existing fusion code](Eye%20reflection%20demo/fuse_reflections.py) expects the course dataset. Adapt its inputs and reject failed registrations. Inspect for double edges. Fusion alone produces a 2D image.
3. **Collect a separate multiview sequence.** Keep objects static and translate your head sideways in small steps, pausing for sharp frames. Aim for 10–15 distinct views. Reserve some for evaluation. A future capture mode must retain full frames or save crop offsets and camera intrinsics adjusted for cropping. The current crop PNGs alone lack that information.
4. **Calibrate and evaluate.** Calibrate the webcam at the same resolution and fixed zoom, fit the limbus with [flatten_eye.py](flatten/flatten_eye.py), inspect masks and pose consistency, and prepare a new dataset with per-view calibration and masks. [to_eyenerf.py](flatten/to_eyenerf.py) updates an existing transforms file. It cannot create all calibration metadata from scratch. Train [EyeNeRF](eyenerf/README.md) on compatible GPU hardware and compare held-out reflections and rendered object positions with the reference photos. Report missing objects and unstable depth.

## Research basis

[Alzayer et al., CVPR 2024, sections 5.2–5.3](https://openaccess.thecvf.com/content/CVPR2024/papers/Alzayer_Seeing_the_World_through_Your_Eyes_CVPR_2024_paper.pdf#page=8) used 5–15 high-quality photographs per scene. They identify resolution, compression and motion blur as challenges for conferencing video. Their [examples and failure cases](https://world-from-eyes.github.io/) show why viewpoint diversity matters. [Nishino and Nayar](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf) explain how the cornea maps the environment into the eye image and why sampling varies across the reflection.
