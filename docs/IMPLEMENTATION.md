# Implementation and limitations

## Flow and interfaces

1. `collect`: user video copy with SHA-256 provenance, Roboflow detector export, or one published public phone-video link.
2. `frames`: JPEG extraction with original frame indices and timestamps for manual box annotation.
3. `vision.YoloDetector`: PyTorch/Ultralytics detection; explicit class names; optional ball-center ROI. Generic COCO does not detect a rim, so calibration is manual by default.
4. `core.BallTracker`: [x,y,vx,vy,ax,ay] Kalman state, covariance prediction using the actual sample interval, Mahalanobis + pixel-distance association gates, short missing-detection propagation, and new segment after a long gap. Initialization selects the highest-confidence ball in the ROI.
5. `core.fit_trajectory`: fit x(t) and y(t) independently as quadratics using normalized time and iterative robust residual weights. Unlike y(x), this supports near-vertical shots. Only raw measured centers enter the fit. A pinhole projection of 3D ballistic motion is not generally a perfect quadratic in image time; this is an approximation for controlled views.
6. `core.forecast`: solve the fitted y(t) for a future descending rim-height intersection. Compare x(t) with the rim interval, subtract ball radius, use fit residual as a tolerance, and return likely_make/likely_miss/uncertain/unknown. No calibrated probability is produced by this geometry.
7. `vision.pose`: pretrained COCO-17 2D keypoints, nearest-wrist shooter initialization followed by spatial association; compute confident elbow/knee angles. No 3D pose, camera extrinsics or biomechanical ground truth.
8. `learning.ShotNet`: normalized/padded 30x13 prefix features, 64/32-unit ReLU layers, sigmoid output. CPU NumPy Adam and binary cross entropy; validation early stopping. No random neural output is substituted when weights are missing.
9. Saved results: CSV track, JSON traces/cache/forecasts, optional MP4 overlay and SVG path. Cache replay avoids paying detector inference costs while tuning tracking.

## Causality

`run --start` is a manually chosen release time. Forecast windows count measured observations since that start (or since a track reset), not arbitrary original frames. Each requested forecast is computed once and stored with its frame/time; later video frames cannot modify it. Geometry always seeks a future descending crossing. New forecasts stop after an observed descending rim-height crossing, and `--cutoff` can impose an earlier first-contact boundary. For banking/rim-contact motion, the human cutoff is necessary: geometry alone does not know when contact starts.

The neural trainer extracts only release <= t < contact. Every group's examples must belong to one split. Longer prefixes, missing tracking and shorter flight times can change which shots qualify for each window. Report per-window sample counts and lead times; do not compare accuracy on different eligible populations without discussing that difference. Reaching 30 points is not guaranteed, especially after using stride or when only a short arc is visible.

## What is not automated

Human video permission review, box annotation, shot event segmentation, release/contact labels and outcome labels. There is no automatic finding of every attempt or verified made-basket counting. A shot with tracking loss is split, not silently stitched together; inspect those cases. The neural model is not pretrained on basketball outcomes and requires your labeled data. The first useful milestone is a correct ball track on your actual video.

## Team boundaries

| Member | Main files / task |
|---|---|
| Karm | `vision.py`, detector dataset review/training/validation |
| Akanksh | `core.BallTracker`, association/gap tuning, CSV/cache quality and center evaluation |
| Ali | `fit_trajectory`, quadratic/Kalman comparison and future-position errors |
| Ted | rim-crossing logic, ShotNet, labels, held-out make/miss evaluation |

Pose extraction spans detection/features and can be optional if it exceeds the proposal's core scope. Pose is not required for the trajectory baseline.

## Verification scope

The tests cover analytic projectile intersections including vertical motion, misses, outliers, insufficient/non-ballistic fits, short gaps, distractors, resets, timestamp ordering, frozen prefix forecasts, post-crossing forecast suppression, feature masks, exclusion of later frames, pose-angle geometry, neural optimization/save/load, split leakage rejection, frame center metrics and training/evaluation on disjoint artificial sessions.

They do not validate real detector accuracy, actual pose keypoints, video codecs/GUI on your computer, dataset server availability, GPU throughput, real shot outcome accuracy or calibration. See `VALIDATION.md` for the actual commands run and outcomes.
