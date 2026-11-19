# Real detector failure: confirmed

**Update:** this document records the earlier generic COCO detector failure. The subsequently supplied basketball-specific checkpoint passed a partial real-clip detection/tracking execution test. See `BASKETBALL_WEIGHTS_SMOKE.md` for the latest result and remaining limitations.

The installed dependencies now load correctly from `.venv`. Observed versions: PyTorch `2.14.1+cpu`, OpenCV `4.14.0`, Ultralytics `8.4.215`. PyTorch reports `cuda_available=False`; the installed build uses CPU even though the laptop has an NVIDIA GPU.

The full 146-frame example `ft1_v108_000302_x264.mp4` produced **zero ball candidates** with generic COCO `yolov8n.pt`, image size 960 and confidence 0.15. This is not a successful end-to-end smoke test.

## Diagnostic experiments actually run

The existing model was additionally tested on 15 flight-area frames (54 through 96 in steps of 3), at image size 1280 and confidence **0.01**, using three views: full image, court crop, and a tighter flight-area crop. That is 45 inference attempts, run on CPU with four threads. Seven attempts returned weak candidates (roughly 0.012–0.019 confidence). Visual inspection showed boxes on court markings or other incorrect positions rather than a coherent ball flight. These are false candidates, not a recovered track.

The lowered threshold must not be used to label this test as passed or to generate training features. Upscaling 320x240 footage does not restore lost image detail. Increasing GPU power does not correct these detection errors.

A second full 146-frame run at `imgsz=1280, confidence=0.10` produced three candidates (frames 0, 1 and 42). Visual inspection found two boxes on the broadcast graphic and one on the court near the shooter, with no usable airborne-ball track. The script executed successfully but the detector **failed visual review**. Three candidates are not three correct ball observations.

## Next valid steps

1. Test a detector already trained for basketball ball localization, using `--weights models/YOUR_BALL_DETECTOR.pt` and its actual class names via `--ball-classes` if needed.
2. If none is available, fine-tune a detector using bounding-box data such as HotShot plus representative low-resolution broadcast frames. Basketball-51's outcome folder labels are not bounding boxes, so they cannot directly fine-tune YOLO detection.
3. Inspect real pre-contact ball tracks and camera motion before creating the shot-classifier training set. A higher-quality fixed-camera sample may be needed if tracking remains unreliable on this dataset.

An example command once **your actual basketball-trained detector file is available**:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_basketball51.py --weights models\YOUR_BALL_DETECTOR.pt --ball-classes "ball,basketball,sports ball" --imgsz 1280 --out runs\basketball_detector_smoke
```

The file above is a placeholder, not a bundled checkpoint. The script now exposes confidence and class-name options, logs detector settings/model classes/PyTorch CUDA status, and uses four CPU threads by default.

The publisher of `abdullahtarek/basketball_analysis` lists pretrained basketball ball weights here:
https://github.com/abdullahtarek/basketball_analysis

That replacement checkpoint has **not** been downloaded or tested in this project. The browser download was blocked when access to its Google Drive origin was declined. No replacement weights are bundled and no download is performed by the smoke script.

**Do not start full make/miss training yet.** It needs valid extracted ball tracks; this failure happens before trajectory fitting or classifier optimization.
