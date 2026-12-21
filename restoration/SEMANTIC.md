# Turn a flat reflection into a scene estimate

Use a square, opaque **flattened reflection** exported by the viewer. Keep the raw eye photo and the multi-panel screenshots out of this step. The original viewer, fusion script and diffusion demo still work independently.

## Try the toy scene on Windows

Run from the repository root in PowerShell with the CUDA environment used for the first demo.

```powershell
.\.venv\Scripts\python.exe restoration/semantic.py "Eye reflection demo/Fused reflection.png" --toys
explorer ".\outputs\semantic\Fused reflection-42"
```

On first use, the script downloads the [compact Real-ESRGAN weights](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0), [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and [ControlNet Tile](https://huggingface.co/lllyasviel/control_v11f1e_sd15_tile). Allow several GB of disk space. By default all image processing stays local. Model offload is on by default. Add `--mode sequential` if CUDA runs out of memory. For a CPU-only preview run with `--restore-only` in place of `--toys`.

Open **comparison.png** to see four panels. The first is the input. The second uses Real-ESRGAN to rebuild a 512 px image from a 128 px version of the enlarged reflection. The last two start from that restored image and use the original as the spatial guide. They share a seed and use denoising strengths 0.38 and 0.62. The higher setting gives the model more freedom to change the scene. If a candidate is filtered it is omitted.

[See the first two panels from the included sample](../Eye%20reflection%20demo/Real-ESRGAN%20comparison.png). Look at the green toy's eyes. Even the restoration model changes their shape. Generated details are interpretations and should stay separate from geometry fitting.

## Use your own capture

```powershell
.\.venv\Scripts\python.exe restoration/semantic.py "my-flat.png" --prompt "A bright window on the left, brown table in the foreground" --seed 7
```

Replace the description with things you can see or omit the prompt entirely. The `--toys` option supplies a hand-written description of the sample, including its colours and layout. It cannot test whether the model independently recognized the toys. Compare with a generic run using `--out outputs/generic`. Change the output directory when comparing prompts with the same filename and seed. The default directory is `outputs/semantic/<input stem>-<seed>`. It includes the prompt and settings in `settings.json`.

## Optional automatic description

Only use this with a reflection you are comfortable sending to OpenAI. The `--vision` flag sends the flattened RGB image as a PNG to the [Responses API](https://developers.openai.com/api/docs/guides/images-vision) for a short description, with storage disabled for the response. API use is billed separately. The generated description can be wrong. The key stays out of the output files. Set `OPENAI_API_KEY` in the environment before running.

```powershell
.\.venv\Scripts\python.exe -m pip install "openai>=1.75,<3"
.\.venv\Scripts\python.exe restoration/semantic.py "my-flat.png" --vision --out outputs/vision
```

For a new Python environment, first install CUDA PyTorch and torchvision and then install `restoration/requirements.txt`. For a missing model download, verify GitHub and Hugging Face access. The Real-ESRGAN file is checked against its SHA-256 digest before loading. You can supply it locally with `--weights PATH`.
