# Run your first video

**Basketball-51 has been inspected locally.** See `docs/BASKETBALL_WEIGHTS_SMOKE.md` for the latest partial real-video smoke result and remaining tracking/camera-motion issues. Do not launch full training until the tracks and alignment pass review.

1. Extract this folder and open a terminal inside it. Use Python 3.10 or 3.11.
2. Install dependencies in a virtual environment; see the README's Install section. For a quick existing environment:

```bash
python -m pip install -r requirements.txt
```

3. Put a **single-shot fixed-camera clip** at `data/raw/shot.mp4`. Trim it to begin at ball release, or set `--start` to the release time in seconds.
4. Draw the rim box; exclude the backboard and hanging net:

```bash
python -m basketball mark-hoop data/raw/shot.mp4 --out data/hoop.json
```

5. Run ball detection, tracking, trajectory prediction and optional player pose:

```bash
python -m basketball run data/raw/shot.mp4 --hoop data/hoop.json --out runs/first_video --pose --imgsz 1280
```

6. Open `runs/first_video/annotated.mp4`. Check that the ball track actually follows the ball. `forecasts.json` contains predictions after 5, 10, 20 and 30 ball observations; unavailable windows are omitted. Use `--cutoff` at first rim/backboard contact for honest early prediction. For example:

```bash
python -m basketball run data/raw/shot.mp4 --hoop data/hoop.json --start 2.4 --cutoff 4.0 --end 4.8 --out runs/shot_01 --pose
```

Replace those times with your video's times. First run downloads pretrained YOLO weights. For GPU add `--device 0`; without pose omit `--pose`.

**What works immediately after setup:** pretrained ball detection + manual rim + Kalman track + geometric shot forecast + optional pretrained 2D player pose. Small/blurred balls may require detector fine-tuning.

**What needs your labeled data:** a useful neural make/miss classifier. Code is provided to train it; real trained shot weights are not bundled. `docs/TRAINING.md` covers annotation, session splits, extraction, training and testing. Do not mistake the geometric forecast for a trained outcome network.

**What was verified:** 18 numerical tests and a partial real-video detection/tracking smoke test with the supplied basketball detector. Pose execution and real-world make/miss accuracy are not established. Use `--weights models/ball_detector_model.pt` in the commands above to select that detector; otherwise they use the generic COCO baseline.

For dataset choices see `docs/DATASETS.md`. HotShot has ball + hoop labels. The originally linked Roboflow dataset has no ball class. No detector-image dataset alone provides shot outcome labels.
