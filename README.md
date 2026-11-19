# Basketball Trajectory Tracking and Shot Prediction

Karm Desai, Akanksh Saxena, Ali Al-Dorzi, Ted Goh

Detect and track a basketball, estimate its trajectory, and predict the shot outcome. Includes optional player pose extraction and a trainable make/miss classifier.

## Required downloads

Download these separately after cloning. Paths are relative to the repository root.

| Resource | Link | Destination |
|---|---|---|
| Basketball-51 dataset | [Download from Kaggle](https://www.kaggle.com/datasets/sarbagyashakya/basketball-51-dataset?resource=download) | Extract into `data/datasets/Basketball_51 dataset/` |
| Pretrained `ball_detector_model.pt` | [Download ball detector](https://drive.google.com/file/d/1KejdrcEnto2AKjdgdo1U1syr5gODp6EL/view?usp=sharing) | Save as `models/ball_detector_model.pt` |
| Reference project and model training | [Basketball analysis on GitHub](https://github.com/abdullahtarek/basketball_analysis/tree/main#-training-the-models) | Reference only; no repository files need to be copied |

The dataset must contain its class folders directly, for example:

- `data/datasets/Basketball_51 dataset/ft0/` - missed free throws
- `data/datasets/Basketball_51 dataset/ft1/` - made free throws
- Other class folders: `2p0`, `2p1`, `3p0`, `3p1`, `mp0`, `mp1`

Data, downloaded/trained weights, virtual environments and generated runs are excluded by `.gitignore`. The pretrained detector comes from the reference project; retain the source attribution and follow its model/dataset usage terms.

## Install

Use Python 3.10 or 3.11. Open a terminal in the repository root.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The small NumPy shot classifier trains on CPU. Detection/pose extraction is slower and can benefit from a GPU. `--device 0` requires CUDA-enabled PyTorch; CPU is the default.

## Smoke test on one real video

After downloading the dataset and weights:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_basketball51.py --weights models\ball_detector_model.pt --out runs\basketball_smoke
```

Linux/macOS:

```bash
python scripts/smoke_basketball51.py --weights models/ball_detector_model.pt --out runs/basketball_smoke
```

Open `runs/basketball_smoke/detections.mp4` and inspect `smoke_report.json`. Use a new output folder per run. Check that boxes follow the actual ball; successful script execution alone does not validate detection accuracy.

Numerical tests on Windows:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Current status

One real free-throw clip was tested with the basketball-specific detector. With a reviewed flight region and gap tolerance, tracking used 11 measured positions across 27 frames and generated 5- and 10-observation forecasts. All 18 numerical tests passed.

**Full training is not yet validated.** Detection gaps, referee-head false positives and camera movement remain. The example's settings were chosen after inspecting it. No real-shot classifier accuracy is claimed, and trained make/miss weights are not bundled. Training needs reviewed pre-contact boundaries, rim alignment and usable tracks.

## Project files

| Location | Purpose |
|---|---|
| `basketball/vision.py` | Detection and optional player pose |
| `basketball/core.py` | Tracking, trajectory fitting and features |
| `basketball/learning.py` | Make/miss classifier |
| `basketball/pipeline.py` | Video processing, caches and overlays |
| `scripts/smoke_basketball51.py` | One-video smoke test and dataset catalog |
| `configs/` | Example annotation/manifest formats |

Further instructions: [your own video](START_HERE.md), [datasets](docs/DATASETS.md), [real smoke results](docs/BASKETBALL_WEIGHTS_SMOKE.md), [training workflow](docs/TRAINING.md), [implementation](docs/IMPLEMENTATION.md). Run `python -m basketball --help` for available commands.
