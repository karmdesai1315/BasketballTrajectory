# Actual dataset check and local smoke test

**Latest update:** the supplied basketball-specific checkpoint now runs on real footage, and a reviewed flight produced 11 measured observations with one track segment. See `BASKETBALL_WEIGHTS_SMOKE.md` for the partial pass and remaining gaps/camera-motion issues. Earlier dependency and generic-detector failures below are historical. Full training readiness has not been established.

The extracted dataset was inspected in `data/datasets/Basketball_51 dataset`.

| Check | Observed result |
|---|---|
| Recognized clips | 10,311 |
| Source-game groups in filenames | 51 |
| Empty files / unexpected clip names | 0 / 0 |
| Total size | 6,474,383,086 bytes |
| Free throws | 1,724 made + 566 missed = 2,290 |
| Inspected sample | `ft1/ft1_v108_000302_x264.mp4` |
| Sample metadata | H.264, 320x240, 23.976 FPS, 146 frames, 6.089 seconds |
| Actual sample decoding | All 146 frames decoded with installed VLC; a 15-frame contact sheet was visually inspected |
| OpenCV / PyTorch / Ultralytics | Absent in the execution Python; installation attempt failed |
| End-to-end detection/trajectory smoke | **Blocked**, not passed |
| Real-data training | Not started |

This is a complete file/name/count audit and a decode check on **one clip**, not a corruption check on every video. Only that sample's dimensions and timing were checked; do not assume every clip is identical.

## Findings from the actual sample

The opening includes a player close-up followed by a cut to the free-throw camera. The framing also moves during the shot, and the ball is only a few pixels across. Do not pass the complete six-second clip into the existing fixed-camera trajectory code and assume it is a valid training example. Use only the shot flight, review ball detection quality, and check whether a fixed rim box remains valid. Some clips may need to be rejected or stabilized.

The folder names provide existing make/miss outcomes, but not ball boxes, pose labels, release/contact timestamps or rim calibration. Those must be generated or reviewed before training the current trajectory-feature classifier. Full-clip make/miss training would risk learning the visible result or scoreboard rather than predicting the shot early.

Thirty real detections before contact may be impossible for some ~24 FPS shots, even with perfect detection. Use whatever 5/10/20/30 windows actually qualify; never add post-contact frames to fill a window.

Free throws are imbalanced: predicting "made" for everything would score about **75.3%** on the full free-throw subset. Track balanced accuracy, per-class recall, and the majority baseline, using game-level splits. Do not randomly mix clips from the same source game between training and test.

## Local commands

Run in the project directory. The smoke test only processes **one video**, even though the catalog lists the whole dataset.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\smoke_basketball51.py --device cpu --out runs\local_smoke_01
```

This creates a complete catalog, metadata report, real YOLO detections, an annotated `detections.mp4`, and a contact sheet. `--pose` also exercises player pose. It exits with an error if dependencies are missing, decoding fails or there are no ball candidates. Successful model execution still requires visual review: a detected head is not a successful basketball track.

To use the laptop GPU, verify `torch.cuda.is_available()` with your installed PyTorch. If true, replace `--device cpu` with `--device 0`. The inspected laptop has an NVIDIA RTX 3050 Laptop GPU with 4,096 MiB VRAM. A small pretrained YOLO model at batch size one is the appropriate starting configuration, but this machine's CUDA inference has not been tested. If GPU memory is insufficient, lower `--imgsz` or use CPU. Do not start by retraining the detector or a large video network.

After ball detections have been reviewed, mark a rim box on a shot-flight frame:

```powershell
.\.venv\Scripts\python.exe -m basketball mark-hoop "data/datasets/Basketball_51 dataset/ft1/ft1_v108_000302_x264.mp4" --time 3.0 --out data\sample_hoop.json
```

`3.0` is a preview-frame choice only; it is not a verified release timestamp. Watch the sample and determine the exact release and first rim/backboard-contact times. Then run:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_basketball51.py --hoop data\sample_hoop.json --start YOUR_RELEASE_SECONDS --cutoff YOUR_CONTACT_SECONDS --out runs\local_trajectory_01
```

Replace the two placeholders with real numbers. This adds a causal trajectory pass. Check its annotated track, rim alignment, track segments and forecasts before creating more training examples. The catalog intentionally leaves temporal/rim fields blank rather than inventing annotations.

## GPU requirement for training

The current make/miss classifier (`ShotNet`) is a small **NumPy MLP**, so training uses CPU and does not require a GPU. YOLO detection/optional pose extraction is the expensive preprocessing stage, and results can be cached. A future image/video CNN or detector fine-tune has a different compute requirement; this smoke test does not benchmark those workloads.

The project is **not yet certified ready for full training**. The next gate is a real YOLO/pose/trajectory run with the dependencies installed, followed by a correctly tracked, pre-contact example. Existing numerical tests do not substitute for that gate.
