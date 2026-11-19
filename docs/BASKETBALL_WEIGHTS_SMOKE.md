# Basketball-specific weights: actual one-clip test

The supplied `models/ball_detector_model.pt` (172,669,123 bytes) loaded successfully. Classes: Ball, Clock, Hoop, Overlay, Player, Ref, Scoreboard. Weights are not included in the code archive.

## Full-clip test

```powershell
.\.venv\Scripts\python.exe scripts\smoke_basketball51.py --weights models\ball_detector_model.pt --out runs\basketball_weights_smoke_01
```

Input: `ft1_v108_000302_x264.mp4`, 146 frames, 320x240, 23.976 FPS. Execution: CPU, PyTorch 2.14.1+cpu, four threads, confidence 0.15, image size 960. All frames decoded and annotated. Ball candidates occurred on 104/146 frames, but this is **not detection accuracy**: the model also calls the referee's head a ball and produces false positives on opening graphics.

The actual airborne ball was visually confirmed in multiple frames. This improves on generic COCO weights, which supplied no usable flight track.

## Flight diagnostic

Reviewed frames 66 through 92. Accepted-center ROI `[80,0,260,100]` excludes the referee head and edge clutter in this specific view. With association gate 40 pixels and missing-observation tolerance 0.5 seconds, cached 960 detections produced 11 measured ball observations across 27 frames, one segment, and forecast windows at 5 and 10 observations. No 20/30-point windows were available.

A second real inference pass on this flight at image size 1280 and confidence 0.05 also produced 11 accepted observations, one segment and the same forecast windows. It took **33.47 seconds on CPU**. During longer gaps, propagated Kalman positions visibly drift before measurements recover.

Local files below `runs/basketball_weights_smoke_01/`:

| File | Contents |
|---|---|
| `detections.mp4` | Full clip with all candidates, including false positives |
| `raw_detections.json` | Detector candidates, original frames and timestamps |
| `flight_1280/detections.mp4` | Short flight, candidate boxes, filtered track and measured points |
| `flight_1280/result.json` | Numerical track/forecast outputs, explicitly not training-ready |
| `flight_1280/tracking_review.jpg` | Sampled frames checked during review |
| `flight_tracking_diagnostic/result.json` | Cached 960 detections with reviewed ROI/gap settings |

## Interpretation

**Partial smoke pass:** checkpoint compatibility, real video inference, filtering, tracking execution and trajectory-fitting execution work on this example.

**Not a full training-readiness pass:** camera framing changes, and the diagnostic uses an approximate fixed rim box, so make/miss forecasts have not been validated. Detection gaps and head false positives remain. Pose inference and real-shot classifier training were not exercised. Generalization to other clips is untested.

ROI and gap settings were selected after viewing this clip; do not apply this ROI across every camera view or report these results as held-out accuracy. Selected shots need reviewed temporal bounds, rim calibration and tracking quality, or the pipeline needs camera-motion handling before broadcast footage can be processed at scale.

The smoke script now exposes `--roi`, `--max-gap` and `--gate`, alongside weights, confidence and class names. ROI filters candidate centers; it does not crop or stabilize images.

ShotNet is a NumPy classifier and trains on CPU. The current PyTorch build is CPU-only despite the laptop's RTX 3050. CUDA inference/throughput has not been tested.
