"""Lazy-loaded YOLO and OpenCV adapters; core tests need neither."""
import numpy as np
from .core import Detection, pose_angles


def cv2_module():
    try:
        import cv2
        return cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is missing. Run: python -m pip install -r requirements.txt") from exc


class YoloDetector:
    def __init__(self, weights="yolov8n.pt", imgsz=960, confidence=.15, device="cpu",
                 ball_classes="sports ball,ball,basketball", hoop_classes="rim,rim_only",
                 pose=False, pose_weights="yolov8n-pose.pt", roi=None):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is missing. Run: python -m pip install -r requirements.txt") from exc
        self.model = YOLO(weights)
        self.pose_model = YOLO(pose_weights) if pose else None
        self.kwargs = dict(imgsz=imgsz, conf=confidence, device=device, verbose=False)
        self.ball_names = {x.strip().lower() for x in ball_classes.split(",")}
        self.hoop_names = {x.strip().lower() for x in hoop_classes.split(",")}
        self.roi = roi
        self.shooter_center = None
        available = {str(x).lower() for x in self.model.names.values()}
        if not available & self.ball_names:
            raise ValueError(f"No requested ball class in model names: {self.model.names}")
        self.has_hoop = bool(available & self.hoop_names)

    def detect(self, frame):
        result = self.model.predict(frame, **self.kwargs)[0]
        balls, hoops = [], []
        if result.boxes is not None:
            for box, confidence, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                             result.boxes.conf.cpu().numpy(),
                                             result.boxes.cls.cpu().numpy()):
                name = str(result.names[int(cls)]).lower()
                d = Detection(box.tolist(), float(confidence))
                if name in self.ball_names:
                    if self.roi is None or self.roi[0] <= d.center[0] <= self.roi[2] and self.roi[1] <= d.center[1] <= self.roi[3]:
                        balls.append(d)
                elif name in self.hoop_names:
                    d.kind = "hoop"; hoops.append(d)
        return balls, hoops

    def pose(self, frame, ball):
        if self.pose_model is None:
            return None
        result = self.pose_model.predict(frame, **self.kwargs)[0]
        if result.keypoints is None or result.keypoints.conf is None or len(result.keypoints.xy) == 0:
            return None
        points = result.keypoints.xy.cpu().numpy(); confidences = result.keypoints.conf.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        centers = (boxes[:, :2]+boxes[:, 2:])/2
        if self.shooter_center is None:
            if ball is None:
                return None  # do not guess the shooter without a ball reference
            scores = []
            for xy, conf in zip(points, confidences):
                wrist = xy[[9,10]][conf[[9,10]] >= .4]
                scores.append(min(np.linalg.norm(wrist-ball, axis=1)) if len(wrist) else float("inf"))
            if not np.isfinite(scores).any():
                return None
            index = int(np.argmin(scores))
        else:
            index = int(np.argmin(np.linalg.norm(centers-self.shooter_center, axis=1)))
            # Refuse a large jump to a different player.
            if np.linalg.norm(centers[index]-self.shooter_center) > max(frame.shape[:2])*.2:
                return None
        self.shooter_center = centers[index]
        k = np.c_[points[index], confidences[index]]
        return {**pose_angles(k), "keypoints": k.tolist(), "box": boxes[index].tolist()}


def mark_hoop(video, output, time=0.):
    import json
    from pathlib import Path
    from .core import validate_hoop
    cv2 = cv2_module(); cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, time*1000); ok, frame = cap.read(); cap.release()
    if not ok:
        raise ValueError("Cannot read calibration frame")
    scale = min(1., 1200/frame.shape[1], 800/frame.shape[0])
    preview = cv2.resize(frame, None, fx=scale, fy=scale)
    x,y,w,h = cv2.selectROI("Draw a tight RIM ONLY box; ENTER saves; C cancels", preview, False, False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise ValueError("No rim selected")
    box = validate_hoop([x/scale,y/scale,(x+w)/scale,(y+h)/scale])
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps({"hoop": box, "video_width": frame.shape[1],
                                       "video_height": frame.shape[0]}, indent=2), encoding="utf-8")
    return box
