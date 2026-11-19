"""Video collection, frame extraction and session-level annotation preparation."""
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
from .pipeline import write_json

SOURCES = {
    "hotshot": {"workspace":"hotshot", "project":"basketball-detection-tqwcs", "version":5,
                "url":"https://universe.roboflow.com/hotshot/basketball-detection-tqwcs",
                "purpose":"Ball + hoop detector training; not shot outcome labels", "license":"CC BY 4.0 (verify source image rights)"},
    "hoops": {"workspace":"dataset-guizy", "project":"basketball-hoop-detection-trsi8", "version":3,
              "url":"https://universe.roboflow.com/dataset-guizy/basketball-hoop-detection-trsi8",
              "purpose":"Hoop/backboard training only; no ball class", "license":"CC BY 4.0"},
    "hooper": {"workspace":"hooper-ibdsr", "project":"basketball-detection-v6", "version":1,
               "url":"https://universe.roboflow.com/hooper-ibdsr/basketball-detection-v6",
               "purpose":"Additional ball/rim detection frames; verify class definitions", "license":"CC BY 4.0 (verify source image rights)"},
    "apidis": {"url":"https://ispgroup.gitlab.io/code/apidis/", "purpose":"Calibrated multi-view game video; sparse ball annotations",
               "license":"Non-commercial video signal processing research; cite APIDIS"},
    "deepsport": {"url":"https://ispgroup.gitlab.io/code/deepsport/", "purpose":"Image pairs for ball/pose evaluation, not complete shot flights",
                  "license":"CC BY-NC-SA; non-commercial research"},
    "phone-video": {"url":"https://github.com/gbikushev/Basketball-Score-Detection-ComputerVision#testing-dataset",
                    "file_id":"1OFHD16w_Bo5I09hUECIOpeh5sW-Oj24L", "purpose":"One public fixed-camera phone video; manually label shots",
                    "license":"No explicit video redistribution license found; do not redistribute"}
}


def collect(source, destination, file=None, version=None):
    destination = Path(destination); destination.mkdir(parents=True,exist_ok=True)
    if source == "local":
        if not file or not Path(file).is_file():
            raise ValueError("--file must name an existing video")
        target = destination/Path(file).name
        if target.exists():
            raise ValueError(f"Already exists: {target}")
        shutil.copy2(file,target)
        hasher = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
        write_json(str(target)+".source.json", {"source":"user local video", "sha256":digest})
        return str(target)
    info = SOURCES[source]
    if source in ("apidis","deepsport"):
        raise ValueError(f"Download the publisher's selected files manually: {info['url']}. These may require Kaggle login; see docs/DATASETS.md")
    if source == "phone-video":
        import gdown
        target = destination/"freethrows_outdoors_ground_1.mp4"
        if target.exists():
            raise ValueError(f"Already exists: {target}")
        result = gdown.download(id=info["file_id"],output=str(target),quiet=False)
        if not result:
            raise RuntimeError("Public video download failed; use the Testing Dataset table in docs/DATASETS.md")
        write_json(str(target)+".source.json", info)
        return str(target)
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise ValueError("Set ROBOFLOW_API_KEY in your environment, or export YOLOv8 format from Universe manually")
    from roboflow import Roboflow
    selected_version = version or info["version"]
    target = destination/f"{source}-v{selected_version}"
    if target.exists():
        raise ValueError(f"Already exists: {target}")
    dataset = Roboflow(api_key=key).workspace(info["workspace"]).project(info["project"]).version(selected_version).download("yolov8",location=str(target))
    write_json(target/"provenance.json",{**info,"downloaded_version":selected_version})
    return dataset.location


def extract_frames(video, out, every=.2, start=0., end=None):
    from .vision import cv2_module
    cv2 = cv2_module()
    if every <= 0 or start < 0 or end is not None and end <= start:
        raise ValueError("Invalid extraction interval or time range")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release(); raise ValueError("Invalid FPS")
    output = Path(out)
    if (output/"frames.csv").exists():
        cap.release(); raise ValueError("Output already contains frames.csv; use a new folder")
    output.mkdir(parents=True,exist_ok=True)
    interval = max(1,round(every*fps)); first = round(start*fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES,first); index=first; rows=[]
    try:
        while end is None or index/fps < end:
            ok,frame=cap.read()
            if not ok: break
            if (index-first)%interval == 0:
                name=f"{Path(video).stem}_{index:07d}.jpg"
                if not cv2.imwrite(str(output/name),frame):
                    raise RuntimeError(f"Failed writing {name}")
                rows.append({"image":name,"video":str(video),"frame":index,"t":index/fps})
            index+=1
    finally:
        cap.release()
    with (output/"frames.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["image","video","frame","t"]); writer.writeheader(); writer.writerows(rows)
    return len(rows)


def split_annotations(source, destination, seed=42):
    """Assign whole sessions to splits BEFORE inference/training. Labels stay manual."""
    import numpy as np
    rows = json.loads(Path(source).read_text(encoding="utf-8"))
    groups = sorted({r["group"] for r in rows})
    if len(groups) < 5:
        raise ValueError("Need at least 5 recording-session groups for train/val/test; 10+ recommended")
    rng=np.random.default_rng(seed); rng.shuffle(groups)
    ntest=max(1,round(len(groups)*.2)); nval=max(1,round(len(groups)*.2))
    mapping={g:"test" if i<ntest else "val" if i<ntest+nval else "train" for i,g in enumerate(groups)}
    # Make all paths absolute so moving the manifest cannot break them.
    parent=Path(source).resolve().parent
    for row in rows:
        row["split"]=mapping[row["group"]]
        for key in ("video","result","hoop_file"):
            if row.get(key): row[key]=str((parent/row[key]).resolve())
    write_json(destination,rows)
    return {s:sorted(g for g,v in mapping.items() if v==s) for s in ("train","val","test")}


def prepare_manifest(manifest, out, **kwargs):
    """Each row is one human-marked shot; run only its release->contact prefix."""
    from .pipeline import run_video
    from .cli import resolve_hoop
    source=Path(manifest).resolve(); rows=json.loads(source.read_text(encoding="utf-8"))
    output=Path(out).resolve(); output.mkdir(parents=True,exist_ok=True)
    ids=set()
    for i,row in enumerate(rows):
        ident=str(row["id"])
        if ident in ids or not ident or not all(c.isalnum() or c in "_-" for c in ident):
            raise ValueError("Shot ids must be unique and contain only letters, digits, underscore or dash")
        ids.add(ident)
        release,contact=float(row["release_t"]),float(row["contact_t"])
        if not 0 <= release < contact:
            raise ValueError(f"Invalid release/contact timestamps for {ident}")
        video=(source.parent/row["video"]).resolve()
        hoop=resolve_hoop(str((source.parent/row["hoop_file"]).resolve())) if row.get("hoop_file") else row["hoop"]
        target=output/ident
        print(f"[{i+1}/{len(rows)}] {ident}",flush=True)
        run_video(video,target,hoop,start=release,end=contact,cutoff=contact,**kwargs)
        row["video"]=str(video); row["result"]=str(target/"result.json")
    destination=output/"manifest.json"; write_json(destination,rows)
    return str(destination)


def evaluate_tracks(result_file, truth_csv, threshold=20.):
    """Center-location evaluation against human labels, not against Kalman values."""
    import numpy as np
    result=json.loads(Path(result_file).read_text(encoding="utf-8"))
    observed={r["frame"]:r for r in result["tracks"] if r["observed"]}
    with Path(truth_csv).open(newline="",encoding="utf-8") as f:
        truth=list(csv.DictReader(f))
    if not truth:
        raise ValueError("No ground truth rows")
    frames=[int(r["frame"]) for r in truth]
    if len(set(frames)) != len(frames):
        raise ValueError("Duplicate ground truth frames")
    errors=[]; visible_count=0; correct=0; fp=0; matched=0
    for r in truth:
        pred=observed.get(int(r["frame"])); visible=str(r.get("visible","1")).lower() in ("1","true","yes")
        if visible:
            visible_count+=1
            if pred:
                error=float(np.hypot(pred["raw_x"]-float(r["x"]),pred["raw_y"]-float(r["y"])))
                errors.append(error); matched+=1; correct+=int(error <= threshold)
        elif pred:
            fp+=1
    return {"labeled_frames":len(truth),"visible_frames":visible_count,"matched_frames":matched,
            "coverage":matched/max(1,visible_count),"within_threshold_recall":correct/max(1,visible_count),
            "threshold_px":threshold,"center_rmse_px":float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "false_positives_on_invisible_frames":fp,
            "note":"Single-ball center metric on labeled frames only; not bounding-box mAP or multi-object IDF1."}


def evaluate_trajectory(result_file, truth_csv):
    """Future pixel error on HUMAN annotations; never scores fitted input points."""
    import numpy as np
    from .core import trajectory_points
    result=json.loads(Path(result_file).read_text(encoding="utf-8"))
    fps=result.get("fps")
    if not fps or fps <= 0:
        raise ValueError("Trajectory evaluation needs the original video FPS in result.json")
    with Path(truth_csv).open(newline="",encoding="utf-8") as f:
        truth=list(csv.DictReader(f))
    report=[]
    for entry in result["forecasts"]:
        for method in ("quadratic","kalman"):
            estimate=entry[method]; fit=estimate.get("fit")
            if not fit:
                continue
            cutoff=entry["t"]
            crossing=estimate.get("crossing_t",cutoff+.5)
            for horizon in (.1,.25,.5):
                samples=[]
                for row in truth:
                    visible=str(row.get("visible","1")).lower() in ("1","true","yes")
                    t=float(row["frame"])/fps
                    if visible and cutoff+1e-8 < t <= min(cutoff+horizon,crossing):
                        predicted=trajectory_points(fit,[t])[0]
                        samples.append(float(np.sum((predicted-[float(row['x']),float(row['y'])])**2)))
                report.append({"segment":entry['segment'],"window":entry['window'],"method":method,
                               "horizon_seconds":horizon,"n":len(samples),
                               "rmse_px":float(np.sqrt(np.mean(samples))) if samples else None})
    return {"errors":report,"note":"Human centers after forecast cutoff; up to indicated horizon and estimated crossing. Report sample counts; no samples means no metric."}
