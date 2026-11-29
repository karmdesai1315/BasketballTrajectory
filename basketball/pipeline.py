from pathlib import Path
from collections import deque
import csv
import json
import math
import numpy as np
from .core import BallTracker, Detection, WINDOWS, forecast, feature_vector, trajectory_points, validate_hoop


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


class Analyzer:
    def __init__(self, hoop, gate=100., max_gap=.35, shot_model=None, windows=WINDOWS, pose_enabled=False):
        self.hoop = validate_hoop(hoop)
        self.tracker = BallTracker(gate=gate, max_gap=max_gap)
        self.rows, self.windows, self.forecasts = [], tuple(windows), []
        self.current_segment = None
        self.prefix = []
        self.crossed_rim_height = False
        self.latest = {"prediction": "unknown", "status": "insufficient_data"}
        self.net = None
        if shot_model:
            from .learning import ShotNet
            self.net = ShotNet.load(shot_model)
            if bool(self.net.metadata["pose_trained"]) != bool(pose_enabled):
                raise ValueError("Pose setting must match classifier training: use --pose or retrain without pose")

    def step(self, frame_index, t, detections, pose=None, prediction_allowed=True):
        row = self.tracker.update(t, detections)
        if row is None:
            return None
        row.update(frame=frame_index, pose=pose or {"valid": False})
        self.rows.append(row)
        if row["segment"] != self.current_segment:
            self.current_segment = row["segment"]; self.prefix = []
            self.crossed_rim_height = False
            self.latest = {"prediction": "unknown", "status": "new_segment"}
        if row["observed"]:
            rim_y = (self.hoop[1]+self.hoop[3])/2
            if self.prefix and self.prefix[-1]["raw_y"] <= rim_y < row["raw_y"]:
                self.crossed_rim_height = True
            self.prefix.append(row)
            n = len(self.prefix)
            # Prefix requests are evaluated once, never recomputed using later frames.
            if n in self.windows and prediction_allowed and not self.crossed_rim_height:
                entry = {"segment": row["segment"], "window": n, "frame": frame_index, "t": t,
                         "quadratic": forecast(self.prefix, self.hoop, "quadratic"),
                         "kalman": forecast(self.prefix, self.hoop, "kalman")}
                if self.net:
                    if n not in self.net.metadata.get("trained_windows", WINDOWS):
                        entry["neural"] = {"prediction": "unknown", "reason": "window_not_trained"}
                    else:
                        p = float(self.net.predict(feature_vector(self.prefix, self.hoop))[0])
                        entry["neural"] = {"prediction": "likely_make" if p >= .5 else "likely_miss",
                                           "probability_make": p, "calibrated": False}
                self.forecasts.append(entry)
                self.latest = entry.get("neural", entry["quadratic"])
        return row

    def result(self):
        return {"schema_version": 1, "hoop": self.hoop, "tracks": self.rows,
                "forecasts": self.forecasts, "observed_outcome": None,
                "note": "Forecasts use only their recorded prefix. 2D rim alignment is not proof of a score."}


def replay(path, out, shot_model=None, gate=100., max_gap=.35):
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    analyzer = Analyzer(source["hoop"], gate=gate, max_gap=max_gap, shot_model=shot_model,
                        pose_enabled=source.get("pose_enabled", False))
    for frame in source["frames"]:
        det = [Detection(**d) for d in frame.get("detections", [])]
        analyzer.step(frame["frame"], frame["t"], det, frame.get("pose"),
                      prediction_allowed=frame.get("prediction_allowed", True))
    result = analyzer.result(); result["source"] = str(path); result["synthetic"] = source.get("synthetic", False)
    result["fps"] = source.get("fps")
    save_outputs(out, result)
    return result


def save_outputs(out, result):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    write_json(out/"result.json", result)
    columns = ["frame","t","segment","observed","raw_x","raw_y","x","y","vx","vy","ax","ay","radius","confidence"]
    with (out/"tracks.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore"); writer.writeheader(); writer.writerows(result["tracks"])
    write_json(out/"forecasts.json", result["forecasts"])
    trajectory_svg(result["tracks"], result["hoop"], out/"trajectory.svg")


def trajectory_svg(rows, hoop, path):
    points = [(r["raw_x"],r["raw_y"]) for r in rows if r["observed"]]
    if not points:
        return
    # SVG is viewable without plotting libraries and contains only numeric coordinates.
    all_points = np.array(points+[(hoop[0],hoop[1]),(hoop[2],hoop[3])])
    x,y = all_points.min(0)-30; w,h = all_points.max(0)-[x,y]+30
    poly = " ".join(f"{a:.2f},{b:.2f}" for a,b in points)
    text = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x} {y} {w} {h}">'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#101820"/>'
            f'<polyline points="{poly}" fill="none" stroke="#ffac38" stroke-width="2"/>'
            f'<rect x="{hoop[0]}" y="{hoop[1]}" width="{hoop[2]-hoop[0]}" height="{hoop[3]-hoop[1]}" fill="none" stroke="#48dcbd" stroke-width="3"/>'
            '</svg>')
    Path(path).write_text(text, encoding="utf-8")


def overlay(frame, row, analyzer):
    """Full scene plus a 3x digital crop that follows the current ball track."""
    from .vision import cv2_module
    cv2 = cv2_module(); h,w = frame.shape[:2]
    zoom_source = frame.copy()
    x1,y1,x2,y2 = map(int, analyzer.hoop)
    cv2.rectangle(frame, (x1,y1), (x2,y2), (80,255,100), 2)

    # Draw a connected, high-contrast trail from measured ball centers.
    trail = analyzer.prefix[-80:]
    for a,b in zip(trail[:-1], trail[1:]):
        cv2.line(frame, (int(a["raw_x"]),int(a["raw_y"])),
                 (int(b["raw_x"]),int(b["raw_y"])), (0,190,255), 2)
    for r in trail:
        cv2.circle(frame, (int(r["raw_x"]),int(r["raw_y"])), 3, (0,190,255), -1)

    center = ((x1+x2)//2,(y1+y2)//2)
    if row:
        cx,cy = (row["raw_x"],row["raw_y"]) if row["observed"] else (row["x"],row["y"])
        center = (int(round(cx)),int(round(cy)))
        radius = max(7,min(16,int(row.get("radius") or 5)))
        color = (0,255,255) if row["observed"] else (180,180,180)
        cv2.rectangle(frame,(center[0]-radius,center[1]-radius),
                      (center[0]+radius,center[1]+radius),color,2)
        cv2.circle(frame,center,4,color,-1)
        pose = row.get("pose", {}); k = pose.get("keypoints")
        if k:
            for a,b in ((5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)):
                if k[a][2] > .4 and k[b][2] > .4:
                    cv2.line(frame, tuple(map(int,k[a][:2])), tuple(map(int,k[b][:2])), (255,180,40), 2)

    if analyzer.forecasts and row:
        latest = analyzer.forecasts[-1]
        if latest["segment"] == row["segment"]:
            fit = latest["quadratic"].get("fit")
            if fit:
                times = np.linspace(fit["last_t"],fit["last_t"]+1.3,50)
                pts = trajectory_points(fit,times)
                for a,b in zip(pts[:-1],pts[1:]):
                    if np.all(np.isfinite([a,b])) and np.max(np.abs([a,b])) < 1e6:
                        cv2.line(frame,tuple(map(int,a)),tuple(map(int,b)),(255,220,60),2)

    # Compact text avoids covering the play or running past a low-resolution edge.
    label = analyzer.latest.get("prediction", "unknown")
    cv2.rectangle(frame,(0,0),(min(w-1,190),43),(20,20,20),-1)
    cv2.putText(frame,"FORECAST: "+label,(6,17),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(frame,f"BALL OBS: {len(analyzer.prefix)} | 2D",(6,36),cv2.FONT_HERSHEY_SIMPLEX,.36,(230,230,230),1,cv2.LINE_AA)

    # Follow the ball in a side pane. At the beginning, center the zoom on the rim.
    crop_w = max(32,w//3); crop_h = max(32,h//3)
    left = max(0,min(w-crop_w,center[0]-crop_w//2))
    top = max(0,min(h-crop_h,center[1]-crop_h//2))
    crop = zoom_source[top:top+crop_h,left:left+crop_w]
    zoom = cv2.resize(crop,(w,h),interpolation=cv2.INTER_CUBIC)
    scale_x,scale_y = w/crop_w,h/crop_h
    if x2 > left and x1 < left+crop_w and y2 > top and y1 < top+crop_h:
        z1=(max(0,int((x1-left)*scale_x)),max(0,int((y1-top)*scale_y)))
        z2=(min(w-1,int((x2-left)*scale_x)),min(h-1,int((y2-top)*scale_y)))
        cv2.rectangle(zoom,z1,z2,(80,255,100),2)
    for a,b in zip(trail[:-1],trail[1:]):
        p1=(int((a["raw_x"]-left)*scale_x),int((a["raw_y"]-top)*scale_y))
        p2=(int((b["raw_x"]-left)*scale_x),int((b["raw_y"]-top)*scale_y))
        cv2.line(zoom,p1,p2,(0,190,255),3)
    zx=int((center[0]-left)*scale_x); zy=int((center[1]-top)*scale_y)
    cv2.circle(zoom,(zx,zy),max(9,int(5*scale_x)),(0,255,255),2)
    cv2.rectangle(zoom,(0,0),(min(w-1,108),22),(20,20,20),-1)
    cv2.putText(zoom,"BALL / RIM ZOOM 3x",(4,16),cv2.FONT_HERSHEY_SIMPLEX,.34,(255,255,255),1,cv2.LINE_AA)
    return np.hstack((frame,zoom))


def run_video(video, out, hoop, weights="yolov8n.pt", pose=False, shot_model=None,
              start=0., end=None, cutoff=None, video_start=None, stride=1, imgsz=960, confidence=.15,
              device="cpu", ball_classes="sports ball,ball,basketball", hoop_classes="rim,rim_only",
              roi=None, gate=None, max_gap=.35, pose_weights="yolov8n-pose.pt", no_video=False):
    from .vision import YoloDetector, cv2_module
    cv2 = cv2_module()
    video_start = start if video_start is None else video_start
    if stride < 1 or start < 0 or video_start < 0 or video_start > start or (end is not None and end <= start) or (cutoff is not None and cutoff <= start):
        raise ValueError("Require 0 <= video_start <= start; end/cutoff must follow start; stride must be positive")
    output = Path(out)
    if (output/"result.json").exists():
        raise ValueError(f"Output already exists: {out}. Choose a new --out directory")
    detector = YoloDetector(weights, imgsz, confidence, device, ball_classes, hoop_classes, pose, pose_weights, roi)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)); width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        cap.release(); raise ValueError("Video has invalid FPS/size; transcode to constant frame rate")
    if isinstance(hoop, str) and hoop == "auto":
        if not detector.has_hoop:
            cap.release(); raise ValueError("This model has no rim class. Use mark-hoop or custom rim weights and --hoop-classes")
        candidates = []
        for i in range(int(start*fps), int(start*fps)+60, 3):
            if end is not None and i/fps >= end:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, frame = cap.read()
            if not ok:
                break
            _, hoops = detector.detect(frame)
            if hoops:
                candidates.append(max(hoops,key=lambda d:(d.box[2]-d.box[0])*d.confidence).box)
        if len(candidates) < 3:
            cap.release(); raise ValueError("Fewer than 3 rim detections: use manual mark-hoop")
        hoop = np.median(candidates,axis=0).tolist()
    hoop = validate_hoop(hoop)
    if not (0 <= hoop[0] < hoop[2] <= width and 0 <= hoop[1] < hoop[3] <= height):
        cap.release(); raise ValueError("Rim box is outside this video's resolution")
    analyzer = Analyzer(hoop, gate=gate or max(width,height)*.08,max_gap=max_gap,
                        shot_model=shot_model,pose_enabled=pose)
    output.mkdir(parents=True,exist_ok=True)
    writer = None
    if not no_video:
        writer = cv2.VideoWriter(str(output/"annotated.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps/stride,(width*2,height))
        if not writer.isOpened():
            cap.release(); raise ValueError("MP4 writer unavailable; try --no-video or install a full OpenCV build")
    cache = {"hoop":hoop,"pose_enabled":pose,"frames":[],"synthetic":False,
             "source_video":str(Path(video).resolve()),"fps":fps,"width":width,"height":height}
    first = int(round(video_start*fps)); cap.set(cv2.CAP_PROP_POS_FRAMES,first); index = first
    try:
        while True:
            if end is not None and index/fps >= end:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if (index-first)%stride == 0:
                t = index/fps
                if t < start:
                    balls=[]; pose_result=None; row=None; allowed=False
                else:
                    balls,_ = detector.detect(frame)
                    nearest = None
                    if balls:
                        if analyzer.tracker.x is None:
                            nearest = max(balls,key=lambda d:d.confidence).center
                        else:
                            nearest = min(balls,key=lambda d:np.linalg.norm(d.center-analyzer.tracker.x[:2])).center
                    pose_result = detector.pose(frame,nearest) if pose else None
                    allowed = cutoff is None or t < cutoff
                    row = analyzer.step(index,t,balls,pose_result,allowed)
                cache["frames"].append({"frame":index,"t":t,"detections":[d.__dict__ for d in balls],
                                         "pose":pose_result,"prediction_allowed":allowed})
                if writer:
                    writer.write(overlay(frame,row,analyzer))
                if len(cache["frames"])%100 == 0:
                    print(f"Processed {len(cache['frames'])} frames, {sum(r['observed'] for r in analyzer.rows)} observations",flush=True)
            index += 1
    finally:
        cap.release()
        if writer:
            writer.release()
    if not cache["frames"]:
        raise ValueError("No frames processed: check --start and --end")
    result = analyzer.result()
    result.update(source=str(Path(video).resolve()),synthetic=False,fps=fps,processed_frames=len(cache["frames"]),
                  config={"weights":weights,"pose":pose,"start":start,"video_start":video_start,"end":end,"cutoff":cutoff,
                          "stride":stride,"imgsz":imgsz,"confidence":confidence,"device":device},
                  warnings=[])
    if not analyzer.rows:
        result["warnings"].append("No ball observations. Increase imgsz, lower confidence, crop ROI, or fine-tune detector.")
    if len({r['segment'] for r in analyzer.rows}) > 1:
        result["warnings"].append("Multiple track segments: inspect identity loss. Each segment's windows restart independently.")
    if not analyzer.forecasts:
        result["warnings"].append("No forecast prefix reached before cutoff. Need >=5 observations after release.")
    save_outputs(output,result); write_json(output/"detections.json",cache)
    return result
