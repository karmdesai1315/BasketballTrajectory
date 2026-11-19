"""Small real neural classifier, implemented in NumPy for CPU portability.

Flattened causal trajectory + optional pose -> 64-ReLU -> 32-ReLU -> sigmoid.
No pretrained make/miss weights are bundled or implied.
"""
from pathlib import Path
import json
import numpy as np
from .core import CHANNELS, feature_vector, WINDOWS


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z, -40, 40)))


def metrics(labels, probabilities):
    y = np.asarray(labels, dtype=int); p = np.asarray(probabilities, dtype=float)
    if len(y) == 0:
        return {"n": 0}
    pred = p >= .5
    tp = int(np.sum(pred & (y == 1))); tn = int(np.sum(~pred & (y == 0)))
    fp = int(np.sum(pred & (y == 0))); fn = int(np.sum(~pred & (y == 1)))
    positive_recall = tp/max(1, tp+fn); negative_recall = tn/max(1, tn+fp)
    return {"n": len(y), "accuracy": float(np.mean(pred == y)),
            "balanced_accuracy": (positive_recall+negative_recall)/2 if len(set(y)) == 2 else None,
            "precision_make": tp/max(1, tp+fp), "recall_make": positive_recall,
            "f1_make": 2*tp/max(1, 2*tp+fp+fn), "brier": float(np.mean((p-y)**2)),
            "log_loss": float(-np.mean(y*np.log(p+1e-8)+(1-y)*np.log(1-p+1e-8))),
            "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}}


class ShotNet:
    def __init__(self, dimensions=30*len(CHANNELS), seed=42):
        rng = np.random.default_rng(seed)
        dims = [dimensions, 64, 32, 1]
        self.params = {}
        for i in range(3):
            self.params[f"W{i}"] = rng.normal(0, np.sqrt(2/dims[i]), (dims[i], dims[i+1]))
            self.params[f"b{i}"] = np.zeros(dims[i+1])
        self.mean = np.zeros(dimensions); self.std = np.ones(dimensions)
        self.metadata = {"max_points": 30, "channels": list(CHANNELS), "pose_trained": False}

    def _forward(self, x):
        x = np.clip((x-self.mean)/self.std, -10, 10)
        z1 = x@self.params["W0"]+self.params["b0"]; h1 = np.maximum(z1, 0)
        z2 = h1@self.params["W1"]+self.params["b1"]; h2 = np.maximum(z2, 0)
        p = sigmoid(h2@self.params["W2"]+self.params["b2"])
        return p, (x, z1, h1, z2, h2)

    def predict(self, x):
        x = np.atleast_2d(x)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite model input")
        return self._forward(x)[0].ravel()

    def train(self, x, y, val_x, val_y, epochs=300, lr=.001, seed=42):
        self.mean = x.mean(0); self.std = np.maximum(x.std(0), .1)
        rng = np.random.default_rng(seed); y = y.reshape(-1, 1)
        m = {k: np.zeros_like(v) for k,v in self.params.items()}
        v = {k: np.zeros_like(v) for k,v in self.params.items()}
        best, best_loss, stale, step = None, float("inf"), 0, 0
        history = []
        for epoch in range(epochs):
            for ix in np.array_split(rng.permutation(len(x)), max(1, (len(x)+31)//32)):
                p, (inp,z1,h1,z2,h2) = self._forward(x[ix]); delta = (p-y[ix])/len(ix)
                grads = {"W2": h2.T@delta, "b2": delta.sum(0)}
                d2 = (delta@self.params["W2"].T)*(z2 > 0)
                grads.update(W1=h1.T@d2, b1=d2.sum(0))
                d1 = (d2@self.params["W1"].T)*(z1 > 0)
                grads.update(W0=inp.T@d1, b0=d1.sum(0))
                step += 1
                for k, g in grads.items():
                    if k.startswith("W"):
                        g += 1e-4*self.params[k]
                    g = np.clip(g, -5, 5)
                    m[k] = .9*m[k]+.1*g; v[k] = .999*v[k]+.001*g*g
                    self.params[k] -= lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
            report = metrics(val_y, self.predict(val_x)); loss = report["log_loss"]
            history.append({"epoch": epoch+1, "validation_log_loss": loss})
            if loss < best_loss-1e-5:
                best_loss = loss; best = {k: z.copy() for k,z in self.params.items()}; stale = 0
            else:
                stale += 1
            if stale >= 30:
                break
        self.params = best
        return history

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.params, mean=self.mean, std=self.std,
                            metadata=np.array(json.dumps(self.metadata)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            metadata = json.loads(str(z["metadata"]))
            if metadata["channels"] != list(CHANNELS) or metadata["max_points"] != 30:
                raise ValueError("Incompatible shot model feature schema")
            model = cls(); model.metadata = metadata
            model.params = {k: z[k].copy() for k in model.params}
            model.mean, model.std = z["mean"].copy(), z["std"].copy()
        return model


def load_examples(manifest, windows=WINDOWS):
    """Dataset rows reference cached run outputs and explicit human contact times.

    Every split must be assigned by group before feature extraction. No target or
    post-contact frame is ever passed to feature_vector.
    """
    manifest = Path(manifest)
    records = json.loads(manifest.read_text(encoding="utf-8"))
    groups, sources, ids, data = {}, {}, set(), []
    for row in records:
        ident = row["id"]
        if ident in ids:
            raise ValueError(f"Duplicate shot id: {ident}")
        ids.add(ident)
        split, group = row["split"], row["group"]
        if split not in ("train", "val", "test") or row["label"] not in (0,1):
            raise ValueError(f"Invalid split/label: {ident}")
        if not group:
            raise ValueError("A recording-session group is required")
        if group in groups and groups[group] != split:
            raise ValueError(f"Data leakage: group {group} appears in multiple splits")
        groups[group] = split
        result_path = (manifest.parent / row["result"]).resolve()
        result = json.loads(result_path.read_text(encoding="utf-8"))
        original_source = str(result.get("source", ""))
        if original_source:
            if original_source in sources and sources[original_source] != split:
                raise ValueError(f"Data leakage: source video appears in multiple splits: {original_source}")
            sources[original_source] = split
        release, contact = float(row["release_t"]), float(row["contact_t"])
        if not release < contact:
            raise ValueError(f"release_t must precede contact_t: {ident}")
        rows = [r for r in result["tracks"] if r["observed"] and release <= r["t"] < contact]
        segments = {r["segment"] for r in rows}
        if len(segments) > 1:
            raise ValueError(f"Track has multiple segments: review/crop shot {ident}")
        for n in windows:
            if len(rows) >= n:
                prefix = rows[:n]
                data.append({"id": ident, "group": group, "split": split, "label": row["label"],
                             "window": n, "lead_seconds": contact-prefix[-1]["t"],
                             "x": feature_vector(prefix, result["hoop"]), "rows": prefix,
                             "hoop": result["hoop"]})
    if not data:
        raise ValueError("No usable pre-contact shot prefixes")
    return data


def train_manifest(manifest, out, epochs=300):
    data = load_examples(manifest)
    splits = {s: [d for d in data if d["split"] == s] for s in ("train","val","test")}
    for name in ("train", "val"):
        if len({d["label"] for d in splits[name]}) < 2:
            raise ValueError(f"{name} needs both made and missed shots in separate session groups")
    x = np.array([d["x"] for d in splits["train"]]); y = np.array([d["label"] for d in splits["train"]])
    vx = np.array([d["x"] for d in splits["val"]]); vy = np.array([d["label"] for d in splits["val"]])
    model = ShotNet()
    model.metadata["pose_trained"] = any(r.get("pose", {}).get("valid", False)
                                          for d in splits["train"] for r in d["rows"])
    model.metadata["training_groups"] = sorted({d["group"] for d in splits["train"]})
    model.metadata["validation_groups"] = sorted({d["group"] for d in splits["val"]})
    model.metadata["trained_windows"] = sorted({d["window"] for d in splits["train"]})
    history = model.train(x, y, vx, vy, epochs=epochs)
    model.save(out)
    report = evaluate_examples(data, model)
    report["history"] = history
    report["warning"] = "Probabilities are uncalibrated; windows from one shot are correlated. Report per-window test metrics."
    report["majority_train_accuracy"] = float(max(y.mean(), 1-y.mean()))
    report["unique_shots"] = {s: len({d['id'] for d in rows}) for s,rows in splits.items()}
    Path(str(out)+".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_examples(data, model):
    from .core import forecast
    report = {}
    for split in ("train", "val", "test"):
        report[split] = {}
        for n in WINDOWS:
            rows = [d for d in data if d["split"] == split and d["window"] == n]
            if not rows:
                continue
            y = [d["label"] for d in rows]
            result = metrics(y, model.predict(np.array([d["x"] for d in rows])))
            result["mean_lead_seconds"] = float(np.mean([d["lead_seconds"] for d in rows]))
            for method in ("quadratic", "kalman"):
                values = [forecast(d["rows"], d["hoop"], method) for d in rows]
                valid = [i for i,v in enumerate(values) if v["prediction"] in ("likely_make", "likely_miss")]
                result[method] = {"coverage": len(valid)/len(rows), "n": len(valid),
                                  "accuracy_on_answered": float(np.mean([
                                      int(values[i]["prediction"] == "likely_make") == y[i] for i in valid])) if valid else None}
            report[split][str(n)] = result
    return report
