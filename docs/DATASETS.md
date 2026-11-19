# Dataset assessment

Publisher pages reviewed on 18 November 2026. Downloads, account access and file contents were not verified in this restricted environment. Counts depend on dataset version. A page's published mAP is not an evaluation of this pipeline.

| Resource | What it actually provides | Fit for this project | Access / terms |
|---|---|---|---|
| [HotShot basketball detection](https://universe.roboflow.com/hotshot/basketball-detection-tqwcs) | Basketball and basketball-hoop boxes; version 5 lists 3,625 images; current project shows more images/versions | Best initial small detector-training candidate among reviewed resources; inspect whether hoop boxes include net | Roboflow YOLOv8 export, API key or browser download; page lists CC BY 4.0 |
| [Hooper Basketball Detection v6](https://universe.roboflow.com/hooper-ibdsr/basketball-detection-v6) | Referenced by the linked tracker as additional busy-gym ball/rim detection frames | Useful next detector data candidate; more clutter than isolated shots. Publisher dataset was not directly inspected here; verify version/schema before use | Roboflow; linked tracker records CC BY 4.0 and 48,110 source images |
| [Your linked hoop dataset](https://universe.roboflow.com/dataset-guizy/basketball-hoop-detection-trsi8) | Backboard, Basketballhoop and SmallBackboard classes; project page shows 456 images | Hoop localization only. Does not train a basketball detector or make/miss net | Roboflow; CC BY 4.0; downloader selects version 3 (406 images on model page) |
| [Published fixed-camera phone-video table](https://github.com/gbikushev/Basketball-Score-Detection-ComputerVision#testing-dataset) | 16 videos of shooting from fixed phone viewpoints; public Drive links, setup metadata and per-video made/missed totals | Closest reviewed resource to your minimum project conditions. Manually mark individual shots/release/contact/outcomes | Public links may expire or require login; no explicit redistribution license found. Downloader selects first outdoor free-throw clip |
| [APIDIS](https://ispgroup.gitlab.io/code/apidis/) | Around two hours, seven viewpoints; calibrated cameras. Ball/player positions for one annotated minute, with approximate 3D localization for the pseudo-synchronized data | Useful later for tracking/calibrated geometry; full games and sparse annotations make it harder than isolated shots. Not a ready-made per-shot classifier dataset | Publisher links raw video and metadata on Kaggle; non-commercial research in video signal processing; cite APIDIS |
| [DeepSport basketball-instants](https://ispgroup.gitlab.io/code/deepsport/) | Successive high-resolution image pairs, ball centers, coarse player keypoints and masks | Ball localization evaluation/extra training data; not full-flight video or make/miss labels. Its player keypoints differ from COCO-17 | Public Kaggle subset; non-commercial, CC BY-NC-SA; cite related work |

## Recommendation

Start with your own fixed-camera recording or selected phone videos from the table, manually mark the rim, and run the COCO ball detector baseline. If it misses balls or follows heads, fine-tune on HotShot plus frames from your training sessions. Keep session/camera groups separate across train/validation/test. Grouping by frame or randomly splitting adjacent frames will inflate performance.

The neural model needs a separate shot-level dataset: label each attempt made/missed, mark its release and first contact time, and extract only the prefix before contact. No reviewed detector-image dataset supplies all of those labels. Video totals cannot identify which individual shot was made. Collect both outcomes across multiple sessions; retain a session/camera holdout for an honest result.

For a small course project, manually labeled controlled clips are more practical than trying to reconstruct all APIDIS shot events. APIDIS becomes useful if the scope expands to calibrated multi-view tracking or 3D trajectory estimation.

## Reviewed implementation reference

[NathanielRecto/Basketball-Shot-Tracker](https://github.com/NathanielRecto/Basketball-Shot-Tracker) demonstrates fixed-camera ball/hoop detection, tracking, event judging and evaluation. Its published results are that author's claims, not results for this project. It describes finding made/missed events, which is a different evaluation target from predicting an outcome before contact. It explicitly notes near-frame leakage in one detector test set. See its [data and software credits](https://github.com/NathanielRecto/Basketball-Shot-Tracker/blob/main/THIRD_PARTY.md) for provenance of HotShot, Hooper and the phone-video table.

This folder contains an independent implementation; no source, weights, video, or images from that tracker are bundled. Ultralytics, datasets and imported weights retain their own licenses. Keep attribution when training, using or publishing results, and confirm underlying footage rights before redistributing a dataset.

## Acquisition commands

```bash
python -m basketball collect phone-video --out data/raw
python -m basketball collect hotshot --out data/datasets
python -m basketball collect hooper --out data/datasets
python -m basketball collect hoops --out data/datasets
```

Roboflow downloads require `ROBOFLOW_API_KEY`. No private API key is included. For APIDIS, choose files from the publisher's [raw part 1](https://www.kaggle.com/datasets/gabrielvanzandycke/apidis-videos-part-1) / [metadata](https://www.kaggle.com/datasets/gabrielvanzandycke/apidis-metadata) links on its page; check the actual current links there if a slug has changed. The project does not bypass login or dataset agreements.

## Recording checklist

- Fixed camera, no digital zoom/cuts, 30–60 FPS if possible; constant frame rate.
- Ball, shooter and rim visible; leave headroom for the apex.
- One active ball; avoid spare balls beside the target rim.
- Mix makes and misses; record multiple sessions rather than only more frames of one session.
- Label first rim/backboard contact, including bank shots, so the model cannot observe an outcome cue.
- For airballs, use descending rim-height crossing as the cutoff; record that convention consistently.
