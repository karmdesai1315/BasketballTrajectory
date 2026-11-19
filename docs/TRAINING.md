# Training the make/miss classifier

Run this workflow only after real ball tracks and camera/rim alignment have passed visual review. See `BASKETBALL_WEIGHTS_SMOKE.md` for the current limitations.

1. Copy `configs/shots.example.json` to `data/shots.json`.
2. Provide each shot's video, outcome (`1=made`, `0=missed`), recording/game group, release time, first rim/backboard-contact time and rim calibration. Existing Basketball-51 outcome labels can be reused; its folder labels do not supply the temporal/rim annotations. For an airball, use the first descending rim-height crossing as the cutoff. All times are absolute seconds in the source video.
3. Keep clips from the same original game/session in one group. Never split adjacent frames or clips from the same game randomly across train/test. Review that training and validation each contain both outcomes.

The paths in a manifest are relative to its location, or absolute. Shot IDs must be unique and contain only letters, numbers, underscore or dash.

With the virtual environment activated, run:

```bash
python -m basketball split-manifest data/shots.json --out data/shots.split.json
python -m basketball prepare data/shots.split.json --weights models/ball_detector_model.pt --out runs/training_tracks --pose --imgsz 1280
python -m basketball train-shot runs/training_tracks/manifest.json --out models/shot_net.npz
python -m basketball evaluate runs/training_tracks/manifest.json --model models/shot_net.npz --out runs/test_metrics.json
```

Optional pose extraction downloads a separate pretrained pose model on first use. Omit `--pose` during preparation if you want a trajectory-only classifier; use the same pose setting at inference.

Preparation processes each shot only before contact and writes one result per shot plus a manifest. Review and correct fragmented or wrong-identity tracks; the loader refuses to merge disconnected track segments. Numerical forecasts are not target labels. Use the existing outcome or a human outcome label.

The NumPy MLP uses prefixes of 5/10/20/30 measured observations when available. Short shots may not qualify for longer windows. Validation loss selects the epoch; report test metrics once, per window with sample counts and lead times. Sigmoid probabilities are uncalibrated. Free throws in the downloaded dataset are imbalanced, so report balanced accuracy and per-class recall alongside the majority baseline.

For a new video, after calibrating the rim and reviewing release/contact times:

```bash
python -m basketball run data/raw/new_shot.mp4 --weights models/ball_detector_model.pt --hoop data/new_hoop.json --shot-model models/shot_net.npz --pose --start 2.4 --cutoff 4.0 --end 4.8 --out runs/neural
```

Replace example times with that video's actual times. A moving camera requires valid alignment or compensation; a fixed rim box is not sufficient for arbitrary broadcast clips.
