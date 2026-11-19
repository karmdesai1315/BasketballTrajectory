# Verification record

18 November 2026, Windows, Python 3.10.11; numerical dependency NumPy available.

| Check | Observed result |
|---|---|
| `python -m unittest discover -s tests -v` | **18 tests passed**, including synthetic end-to-end tracking, neural training and held-out synthetic-session evaluation |
| `python -m basketball demo --out examples/demo` | Passed; generated artificial make and miss traces and 4 prefix forecasts for each |
| `python -m basketball replay examples/demo/make.detections.json --out runs/cli_replay` | Passed; produced 4 forecasts and output files |
| `python -m compileall -q basketball tests` | Passed before final documentation-only changes; rerun included in final packaging check |
| `python -m basketball --help` | Passed; command discovery works without OpenCV/PyTorch |
| Real-video YOLO / optional pose | **Not run:** OpenCV, PyTorch and Ultralytics unavailable; package download failed in this environment |
| Real detector / outcome training | **Not run:** no downloaded detector data or human-labeled shot dataset |
| Dataset downloads / calibration GUI / MP4 encoding | **Not verified here**; commands provided for a networked desktop environment |

The tests do not establish basketball detection quality or real make/miss accuracy. Their numerical and artificial-data checks are described in `docs/IMPLEMENTATION.md`. The synthetic demo is labeled as such in its inputs/results; no artificial-trained model is supplied as a real trained classifier.

The delivered folder contains all source, requirements, example configurations, tests, documentation and numerical demo outputs. It excludes installed environments, downloaded footage, third-party weights and temporary test artifacts. On a machine with internet access, install requirements and follow `START_HERE.md` to validate actual footage.
