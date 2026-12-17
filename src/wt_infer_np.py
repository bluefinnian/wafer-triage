"""NumPy-only twin of wt_infer.Triage (same routing rules, same outputs) for hosts without PyTorch,
such as the in-browser demo. Weights come from export_numpy.py; check_numpy_twin.py checks it against PyTorch."""
import json, os
import numpy as np

S = 32
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]


def resize32(m):
    m = np.asarray(m); h, w = m.shape
    ri = np.minimum((np.arange(S) + 0.5) * h / S, h - 1).astype(int)
    ci = np.minimum((np.arange(S) + 0.5) * w / S, w - 1).astype(int)
    return m[np.ix_(ri, ci)].astype(np.uint8)


def to_array(maps_u8):
    a = np.asarray(maps_u8)
    return np.stack([(a > 0), (a == 2)], axis=1).astype(np.float32)


def conv3_relu(x, w, b):
    """3x3 convolution, padding 1, then ReLU. x (B,C,H,W), w (O,C,3,3)."""
    B, C, H, W = x.shape
    p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.stack([p[:, :, i:i + H, j:j + W] for i in range(3) for j in range(3)], axis=2)  # B,C,9,H,W
    y = np.einsum("bckhw,ock->bohw", cols, w.reshape(w.shape[0], C, 9), optimize=True) + b[None, :, None, None]
    return np.maximum(y, 0, out=y)


def pool2(x):
    B, C, H, W = x.shape
    return x.reshape(B, C, H // 2, 2, W // 2, 2).max((3, 5))


class Triage:
    def __init__(self, model_dir):
        self.p = dict(np.load(os.path.join(model_dir, "model_np.npz")))
        c = json.load(open(os.path.join(model_dir, "calibration.json")))
        self.T, self.auto_threshold = float(c["temperature"]), float(c["auto_accept_confidence"])
        self.calib = c
        g = np.load(os.path.join(model_dir, "novelty_ref.npz"))
        self.mu, self.sd, self.nov_thr = g["mu"], g["sd"], float(g["threshold"])
        self.ref = g["ref"].astype(np.float32); self.ref_sq = (self.ref ** 2).sum(1)
        self.known = {tuple(s) for s in json.load(open(os.path.join(model_dir, "known_shapes.json")))["known_grid_shapes"]}

    def embed(self, x):
        p = self.p
        for b in (1, 2, 3):
            x = conv3_relu(x, p[f"b{b}c0_w"], p[f"b{b}c0_b"])
            x = conv3_relu(x, p[f"b{b}c1_w"], p[f"b{b}c1_b"])
            if b < 3:
                x = pool2(x)
        return x.mean((2, 3))

    def score(self, maps32, bs=256):
        P, E = [], []
        for i in range(0, len(maps32), bs):
            x = to_array(maps32[i:i + bs])
            logits = self.embed(x) @ self.p["head_w"].T + self.p["head_b"]
            z = logits / self.T; z = np.exp(z - z.max(1, keepdims=True)); P.append(z / z.sum(1, keepdims=True))
            E.append(sum(self.embed(np.ascontiguousarray(np.rot90(x, k, (2, 3)))) for k in range(4)) / 4)
        P, E = np.concatenate(P), np.concatenate(E)
        q = (E - self.mu) / self.sd
        d2 = np.maximum((q ** 2).sum(1)[:, None] - 2 * q @ self.ref.T + self.ref_sq[None], 0)
        nov = np.sqrt(np.sort(d2, 1)[:, :10]).mean(1)
        return P, nov

    def triage(self, raw_maps):
        m32 = np.stack([resize32(m) for m in raw_maps])
        P, nov = self.score(m32); pred = P.argmax(1); conf = P.max(1)
        rows = []
        for i, m in enumerate(raw_maps):
            r = {"index": i, "predicted": CLASSES[pred[i]], "confidence": float(conf[i]), "p_any_defect": float(1 - P[i, 0]),
                 "novelty": float(nov[i]), "needs_human": float(1 - conf[i])}
            if not (np.asarray(m) == 2).any():
                r.update(route="auto", reason="clean: no failing dies", predicted="clean", needs_human=0.0)
            elif tuple(np.asarray(m).shape) not in self.known:
                r.update(route="human", reason="unknown product (grid size never labelled)", needs_human=1.0)
            elif nov[i] > self.nov_thr:
                r.update(route="human", reason="unlike any labelled map", needs_human=1.0)
            elif conf[i] < self.auto_threshold:
                r.update(route="human", reason="low confidence")
            else:
                r.update(route="auto", reason="confident")
            rows.append(r)
        return sorted(rows, key=lambda r: (r["route"] != "human", -r["needs_human"])), m32
