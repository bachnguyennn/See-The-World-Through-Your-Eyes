# Restore an eye reflection

[Try the four-panel Real-ESRGAN and ControlNet demo](SEMANTIC.md) with local or optional vision-guided prompts.

## Use the trained model now

Open [the viewer](../Eye%20reflection%20demo/Live%20reflection.html) in Chrome. Start with **Use sample**, then enable **AI restoration** and **Boost contrast**. Toggle restoration off to compare. Leave sharpening off initially to avoid amplifying pixel edges. The [comparison](../Eye%20reflection%20demo/AI%20comparison.png) shows the unedited sample on the left and restoration plus contrast on the right.

For a webcam capture, select **Use webcam**, click an eye and drag from its centre to the outer edge of the iris. Choose **Center on an object** if the reflection is off-centre. Save the input and AI outputs separately with **Save PNG**. A large, bright subject and a sharply focused iris help more than digital zoom. For very small eyes the model may amplify compression artifacts.

The viewer contains the weights and runs offline. The network predicts a bounded brightness correction with three convolutional layers. Colour comes from the flattened input. Its scale changes with the marked iris size. No browser inference service or GPU setup is required.

## Optional NVIDIA diffusion demo

On your GPU machine, copy this project and use a separate Python environment with [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/). From the project root run

```sh
python -m pip install -r restoration/requirements.txt
python restoration/diffusion.py "Eye reflection demo/Fused reflection.png"
```

Use a viewer-exported flat PNG in place of the sample. Avoid raw eyes and comparison boards. The first run downloads [Stable Diffusion x4](https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler). Inference runs on your machine. The default checks free VRAM at startup. It selects full CUDA at 10 GiB free, model offload at 6–10 GiB and sequential offload below 6 GiB. These are tuning heuristics. If CUDA runs out of memory, close other GPU applications and retry with `--mode model`, then `--mode sequential` for the slowest, lowest-memory option. The older `--offload` flag still selects model offload. The script reduces the input to 128 × 128 for the [4× pipeline](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/upscale). It renders two seeds into `outputs/diffusion`, each with a contact sheet, generated candidate and blended output. The edge-guided blend strengthens contours present in the source and uses smoothed diffusion detail only where it reinforces those contours. Files ending in `-clean-comparison.png` show the input, blend and raw diffusion result. To reuse saved generated PNGs without rerunning diffusion, use the original input path, output folder and starting seed.

```sh
python restoration/diffusion.py "Eye reflection demo/Fused reflection.png" --reblend --seed 42
```

Try `--strength 0.3` for a lighter effect. It controls the blend only.

Diffusion can invent objects, lettering and faces. Compare both seeds with the input and label any generated result in your demo. Agreement between seeds cannot establish what was actually present. Use the original photo for geometry and the generated version only for display.

## Retrain the browser model

With PyTorch installed, use a folder of sharp JPEG or PNG photos showing scenes similar to what you want to capture. Keep separate test scenes out of that folder. Training caches photos in RAM, so start with a few hundred.

```sh
python -m pip install numpy opencv-python scikit-image
python restoration/train.py --device cuda --photos "path/to/sharp-scenes" --steps 10000 --batch 32
python restoration/embed.py
```

Reload the viewer after embedding. Back up the shipped weights first if you want to compare models. The trainer synthesizes degraded patches from sharp photos, so no manual pairing is needed. It simulates blur, sampling, noise and enlargement. It does not simulate every iris pattern, glare or webcam processing artifact.

The bundled checkpoint used 1,800 CPU steps, batch 12, seed 42, ten bundled scikit-image training images and 96 simulated validation patches from three other images. The best validation result was 28.164 dB luminance PSNR versus 27.123 dB for bilinear interpolation. The validation set selected the checkpoint. These numbers do not measure real webcam quality. The browser applies the learned correction on an adaptive grid and may differ from training-time validation.
