"""Numerical tracking, projectile fitting and prefix-only model features.

Image coordinates: x right, y down; seconds from the original video.
Only detector observations enter the fit. Kalman extrapolations are marked.
"""
from dataclasses import dataclass
import math
import numpy as np

WINDOWS = (5, 10, 20, 30)
CHANNELS = ("time", "x", "y", "vx", "vy", "radius", "confidence",
            "left_elbow", "right_elbow", "left_knee", "right_knee", "pose_valid", "valid")


@dataclass
class Detection:
    box: list
    confidence: float
    kind: str = "ball"

    @property
    def center(self):
        a, b, c, d = self.box
        return np.array([(a+c)/2, (b+d)/2], dtype=float)

    @property
    def radius(self):
        a, b, c, d = self.box
        return max(c-a, d-b)/2


def validate_hoop(box):
    b = np.asarray(box, dtype=float)
    if b.shape != (4,) or not np.isfinite(b).all() or b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError("Hoop must be a rim-only x1,y1,x2,y2 box with positive width/height")
    return b.tolist()


class BallTracker:
    """Single-ball constant-acceleration Kalman tracker with innovation gating.

    A gap over max_gap starts a new segment. Never silently join separate arcs.
    Multiple balls and long occlusions require manual clip/ROI selection.
    """
    def __init__(self, gate=100., max_gap=.35, process_noise=5000., measurement_noise=16.):
        self.gate, self.max_gap = gate, max_gap
        self.q, self.r = process_noise, measurement_noise
        self.x = None
        self.P = None
        self.time = None
        self.last_seen = None
        self.segment = -1
        self.observation_count = 0

    def update(self, t, detections):
        if self.time is not None and t <= self.time:
            raise ValueError("Tracker timestamps must strictly increase")
        if self.last_seen is not None and t-self.last_seen > self.max_gap:
            self.x = None
        dt = 0 if self.time is None else t-self.time
        self.time = t
        H = np.zeros((2, 6)); H[0, 0] = H[1, 1] = 1
        if self.x is not None:
            F = np.eye(6)
            for p, v, a in ((0, 2, 4), (1, 3, 5)):
                F[p, v] = dt; F[p, a] = .5*dt*dt; F[v, a] = dt
            G = np.zeros((6, 2))
            for axis in range(2):
                G[axis, axis] = dt**3/6
                G[axis+2, axis] = dt**2/2
                G[axis+4, axis] = dt
            self.x = F@self.x
            self.P = F@self.P@F.T + self.q*(G@G.T) + np.eye(6)*1e-6
        selected = None
        if detections:
            if self.x is None:
                selected = max(detections, key=lambda d: d.confidence)
                self.x = np.r_[selected.center, [0., 0., 0., 0.]]
                self.P = np.diag([self.r, self.r, 1e5, 1e5, 1e6, 1e6])
                self.segment += 1; self.observation_count = 0
            else:
                S = H@self.P@H.T + np.eye(2)*self.r
                candidates = []
                for d in detections:
                    innovation = d.center-self.x[:2]
                    m = float(innovation@np.linalg.solve(S, innovation))
                    # During initialization velocity is unknown; covariance handles this.
                    distance_limit = self.gate*(2 if self.observation_count < 3 else 1)
                    if m < 25 and np.linalg.norm(innovation) < distance_limit:
                        candidates.append((m-2*d.confidence, d))
                if candidates:
                    selected = min(candidates, key=lambda z: z[0])[1]
                    K = self.P@H.T@np.linalg.inv(S)
                    self.x += K@(selected.center-H@self.x)
                    I = np.eye(6)-K@H
                    self.P = I@self.P@I.T + K@(np.eye(2)*self.r)@K.T
        if selected:
            self.last_seen = t; self.observation_count += 1
        if self.x is None:
            return None
        return {"t": float(t), "x": float(self.x[0]), "y": float(self.x[1]),
                "vx": float(self.x[2]), "vy": float(self.x[3]),
                "ax": float(self.x[4]), "ay": float(self.x[5]),
                "observed": selected is not None, "segment": self.segment,
                "raw_x": float(selected.center[0]) if selected else None,
                "raw_y": float(selected.center[1]) if selected else None,
                "confidence": float(selected.confidence) if selected else 0.,
                "radius": float(selected.radius) if selected else None}


def fit_trajectory(rows):
    """Robust least squares x(t), y(t), quadratic in time (not y(x))."""
    rows = [r for r in rows if r.get("observed", True)]
    if len(rows) < 5:
        return None
    ts = np.array([r["t"] for r in rows]); origin = ts[0]
    scale = ts[-1]-origin
    if scale < .04:
        return None
    u = (ts-origin)/scale
    A = np.c_[np.ones(len(u)), u, u*u]
    points = np.array([[r.get("raw_x", r["x"]), r.get("raw_y", r["y"])] for r in rows])
    if not np.isfinite(points).all() or np.linalg.matrix_rank(A) < 3:
        return None
    weights = np.ones(len(u))
    for _ in range(5):
        coef = np.linalg.lstsq(A*weights[:, None]**.5, points*weights[:, None]**.5, rcond=None)[0]
        errors = np.linalg.norm(A@coef-points, axis=1)
        robust_scale = max(1., 1.4826*np.median(np.abs(errors-np.median(errors))))
        weights = np.minimum(1., 2.5*robust_scale/np.maximum(errors, 1e-8))
    rmse = float(np.sqrt(np.mean(np.sum((A@coef-points)**2, axis=1))))
    return {"origin": float(origin), "scale": float(scale), "coef": coef.tolist(),
            "rmse_px": rmse, "last_t": float(ts[-1]), "n": len(rows)}


def trajectory_points(fit, times):
    u = (np.asarray(times)-fit["origin"])/fit["scale"]
    return np.stack([np.ones_like(u), u, u*u], axis=-1)@np.asarray(fit["coef"])


def forecast(rows, hoop, method="quadratic", horizon=2.):
    """Predict a FUTURE downward crossing of the projected rim plane.

    Rim alignment is a 2D geometric proxy, never a guaranteed made basket.
    """
    hoop = validate_hoop(hoop)
    observed = [r for r in rows if r.get("observed", True)]
    if not observed:
        return {"status": "insufficient_data", "prediction": "unknown"}
    if method == "quadratic":
        fit = fit_trajectory(observed)
        if fit is None:
            return {"status": "insufficient_data", "prediction": "unknown"}
    elif method == "kalman":
        if len(observed) < 5:
            return {"status": "insufficient_data", "prediction": "unknown"}
        r = observed[-1]
        fit = {"origin": r["t"], "scale": 1., "coef": [[r["x"], r["y"]],
               [r["vx"], r["vy"]], [.5*r["ax"], .5*r["ay"]]], "last_t": r["t"],
               "rmse_px": None, "n": len(observed)}
    else:
        raise ValueError("Unknown trajectory method")
    c = np.array(fit["coef"]); rim_y = (hoop[1]+hoop[3])/2
    result = {"status": "no_future_descending_crossing", "prediction": "unknown", "fit": fit,
              "observations": len(observed), "cutoff_t": observed[-1]["t"]}
    if c[2, 1] <= 1e-6:
        result["status"] = "non_ballistic_fit"; return result
    roots = np.roots([c[2, 1], c[1, 1], c[0, 1]-rim_y])
    for root in sorted(roots, key=lambda x: float(np.real(x))):
        if abs(np.imag(root)) > 1e-6:
            continue
        u = float(np.real(root)); t = fit["origin"]+u*fit["scale"]
        if not (fit["last_t"] < t <= fit["last_t"]+horizon) or c[1, 1]+2*c[2, 1]*u <= 0:
            continue
        x = float(c[0, 0]+c[1, 0]*u+c[2, 0]*u*u)
        radii = [r["radius"] for r in observed[-5:] if r.get("radius") is not None]
        radius = float(np.median(radii)) if radii else 0.
        margin = min(x-hoop[0], hoop[2]-x)-radius
        tolerance = max(2., fit.get("rmse_px") or 0.)
        prediction = "likely_make" if margin > tolerance else "likely_miss" if margin < -tolerance else "uncertain"
        result.update(status="projected_crossing", prediction=prediction, crossing_t=float(t),
                      crossing_x=x, rim_y=rim_y, clearance_px=float(margin),
                      lead_seconds=float(t-fit["last_t"]), probability=None)
        return result
    return result


def feature_vector(rows, hoop, max_points=30):
    """First max_points detector observations only; padding has a validity mask."""
    rows = [r for r in rows if r.get("observed", True)][:max_points]
    if not rows:
        raise ValueError("No observations for features")
    x1, y1, x2, y2 = validate_hoop(hoop); width = x2-x1
    out = np.zeros((max_points, len(CHANNELS)), dtype=np.float32)
    prev = None
    for i, r in enumerate(rows):
        x, y = r.get("raw_x", r["x"]), r.get("raw_y", r["y"])
        vx, vy = 0., 0.
        if prev is not None:
            dt = r["t"]-prev["t"]
            if dt <= 0:
                raise ValueError("Feature timestamps must increase")
            vx = (x-prev.get("raw_x", prev["x"]))/dt/width
            vy = (y-prev.get("raw_y", prev["y"]))/dt/width
        pose = r.get("pose", {}) or {}
        angles = [pose.get(k, 0.)/180 for k in CHANNELS[7:11]]
        out[i] = [r["t"]-rows[0]["t"], (x-(x1+x2)/2)/width, (y-(y1+y2)/2)/width,
                  vx, vy, (r.get("radius") or 0)/width, r.get("confidence", 0.),
                  *angles, float(pose.get("valid", False)), 1.]
        prev = r
    return out.ravel()


def angle(a, b, c):
    u, v = np.asarray(a)-b, np.asarray(c)-b
    denom = np.linalg.norm(u)*np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(u@v/denom, -1, 1)))) if denom > 1e-9 else None


def pose_angles(keypoints):
    """COCO-17 [x,y,confidence]; 2D angles, not calibrated biomechanics."""
    k = np.asarray(keypoints)
    out = {"valid": False}
    if k.shape != (17, 3):
        return out
    for name, ids in {"left_elbow": (5,7,9), "right_elbow": (6,8,10),
                      "left_knee": (11,13,15), "right_knee": (12,14,16)}.items():
        if np.all(k[list(ids), 2] >= .4):
            value = angle(*k[list(ids), :2])
            if value is not None:
                out[name] = value
    out["valid"] = len(out) > 1
    return out
