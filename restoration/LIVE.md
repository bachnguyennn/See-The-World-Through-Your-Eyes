# Live webcam reflection viewer

Run from the repository root. Use a separate capture environment so MediaPipe's OpenCV package does not interfere with the GPU environment. The preview runs on the camera computer. Pressing G uses the existing CUDA environment on that same computer.

## Windows PowerShell

```powershell
python -m venv .venv-live
.\.venv-live\Scripts\python.exe -m pip install -r restoration/requirements-live.txt
.\.venv-live\Scripts\python.exe restoration/live.py
```

## Mac with Apple silicon

```sh
python3 -m venv .venv-live
.venv-live/bin/python -m pip install -r restoration/requirements-live.txt
.venv-live/bin/python restoration/live.py
```

The first run downloads a verified [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) model. Grant camera access to the terminal or Python when prompted. For another camera append `--camera 1`. If tracking drops, move back until your full face is visible. Look toward the lens, keep the display dim and put a large well-lit object near the camera. The preview is unmirrored.

| Key | Action |
|---|---|
| E | Switch between the eyes on the left and right of the image. |
| Space | Hold still for 12 usable frames. The last panel shows the saved result. |
| G | Run the existing GPU pipeline on the last saved flat PNG. A second window shows the comparison when ready. Uses the generic local prompt. |
| Q or Esc | Close capture and release the camera. A generation already running can finish separately. |

The viewer requests 1080p and shows the actual stream size. The green circle is the estimated iris boundary. Flat view uses a centred 70-degree frontal approximation. A 256 px preview can still contain only a few independent scene samples. Larger, sharper iris images generally give more useful results. The tracker assumes a single face. Use your own eye or a consenting participant.

Each burst creates a timestamped folder in `outputs/live` with the best eye crop, best single flat view, merged `eye-...-flat.png` and `capture.json`. No full face frame is saved. Keep eye crops private. The sharpest accepted frame anchors a translation-only alignment. The app discards weak matches and limits changes to reduce ghosting. If only one frame passes, you get that frame alone. Check the number used in the status bar. Merging can reduce noise but cannot guarantee additional detail.

## Separate webcam and GPU machines

Transfer just the merged `eye-...-flat.png` to your Windows repository. Replace the example filename below with the file you copied.

```powershell
.\.venv\Scripts\python.exe restoration/semantic.py "eye-EXAMPLE-flat.png"
```

On Windows with a webcam connected directly, G uses `.venv\Scripts\python.exe` under the project root. Override this with `--gpu-python PATH`. The first GPU run downloads model weights. [More generation options](SEMANTIC.md). Treat both generated views as estimates. No API key is required.

To test without a camera use `--video clip.mp4 --headless` for a single burst. To run the offline unit tests use `python -m unittest restoration.test_live` in the capture environment.
