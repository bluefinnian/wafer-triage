"""NumPy-only twin of wt_infer.Triage (same routing rules, both modes, same outputs) for hosts without PyTorch,
such as the in-browser demo. Weights come from export_numpy.py (model.pt -> model_np.npz, one file per ensemble
member); check_numpy_twin.py checks it against PyTorch. Keep the routing code below in step with wt_infer.py."""
import json, os
import numpy as np

S = 32
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]


def resize32(m):
    m = np.asarray(m); h, w = m.shape
    ri = np.minimum((np.arange(S) + 0.5) * h / S, h - 1).astype(int)
    ci = np.minimum((np.arange(S) + 0.5) * w / S, w - 1).astype(int)
    return m[np.ix_(ri, ci)].astype(np.uint8)


def resize_ml(m, s=52):
    """Same as ml_data.resize: nearest-neighbour resize to the multi-label model's 52x52 grid."""
    m = np.asarray(m); h, w = m.shape
    ri = np.minimum((np.arange(s) + 0.5) * h / s, h - 1).astype(int); ci = np.minimum((np.arange(s) + 0.5) * w / s, w - 1).astype(int)
    return m[np.ix_(ri, ci)]


def to_array(maps_u8):
    a = np.asarray(maps_u8)
    return np.stack([(a > 0), (a == 2)], axis=1).astype(np.float32)


STRIPE_GAP = 0.4


def row_stripe_gap(m):
    """Same as wt_infer.row_stripe_gap: period-4 row-stripe score."""
    m = np.asarray(m); w = (m > 0).sum(1); f = (m == 2).sum(1); r = np.flatnonzero(w > 0)
    if len(r) < 8: return 0.0
    fr = f[r] / w[r]; best = 0.0
    for ph in range(4):
        a = ((r + ph) % 4) < 2
        if a.all() or (~a).all(): continue
        best = max(best, float(fr[a].mean() - fr[~a].mean()))
    return best


def np_weights_name(pt_name):
    return pt_name[:-3] + "_np.npz" if pt_name.endswith(".pt") else pt_name + "_np.npz"


def conv3_relu(x, w, b):
    """3x3 convolution, padding 1, then ReLU. x (B,C,H,W), w (O,C,3,3)."""
    B, C, H, W = x.shape
    p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.stack([p[:, :, i:i + H, j:j + W] for i in range(3) for j in range(3)], axis=2)  # B,C,9,H,W
    y = np.einsum("bckhw,ock->bohw", cols, w.reshape(w.shape[0], C, 9), optimize=True) + b[None, :, None, None]
    return np.maximum(y, 0, out=y)


def pool2(x):
    """2x2 max pooling, by comparing the four pixels of each block (several times faster than a reshape and max)."""
    top = np.maximum(x[:, :, ::2, ::2], x[:, :, ::2, 1::2]); low = np.maximum(x[:, :, 1::2, ::2], x[:, :, 1::2, 1::2])
    return np.maximum(top, low, out=top)


class Triage:
    def __init__(self, model_dir, no_review=False):
        c = json.load(open(os.path.join(model_dir, "calibration.json")))
        self.members = [dict(np.load(os.path.join(model_dir, np_weights_name(f)))) for f in c.get("members", ["model.pt"])]
        self.p = self.members[0]   # embedding for the novelty gate comes from the first member
        self.no_review = no_review
        self.defect_threshold = float(c["no_review"]["defect_threshold"]) if no_review else None
        self.ml = None
        if "multilabel" in c:   # multi-label model (optional): every defect type present on a wafer
            mc = c["multilabel"]; self.ml = dict(np.load(os.path.join(model_dir, np_weights_name(mc["file"]))))
            self.ml_thr = np.array([mc["thresholds"][k] for k in CLASSES[1:]])
            self.ml2, self.ml2_w = None, 0.0
            if "ensemble" in mc:   # second type model averaged in with weight w (see wt_infer.py)
                self.ml2 = dict(np.load(os.path.join(model_dir, np_weights_name(mc["ensemble"]["file"]))))
                self.ml2_w = float(mc["ensemble"]["weight"])
            self.ml_views = int(mc.get("views", 1))   # test-time 90-degree turns averaged (see wt_infer.py)
        self.bank = None
        bp = os.path.join(model_dir, "similar_bank.npz")
        if self.ml is not None and os.path.exists(bp):
            b = np.load(bp, allow_pickle=False); self.bank = {k: b[k] for k in b.files}
            self.bank_sq = (self.bank["E"].astype(np.float64) ** 2).sum(1)
        self.checker = None
        if no_review and "checker" in c["no_review"] and os.path.exists(os.path.join(model_dir, "checker_np.npz")):
            from wt_shape_np import Checker   # NumPy export of checker.pkl (export_checker_numpy.py)
            self.checker = Checker(os.path.join(model_dir, "checker_np.npz"))
            self.checker_threshold = float(c["no_review"]["checker"]["threshold"])
            self.check2 = c["no_review"].get("second_check")   # see wt_infer.py
            if self.check2:
                self.checker2 = Checker(os.path.join(model_dir, self.check2["file"][:-4] + "_np.npz")); self.checker_threshold = float(self.check2["threshold"])
                self.detectors = [dict(np.load(os.path.join(model_dir, np_weights_name(f)))) for f in self.check2["detectors"]]
        self.T, self.auto_threshold = float(c["temperature"]), float(c["auto_accept_confidence"])
        self.calib = c
        g = np.load(os.path.join(model_dir, "novelty_ref.npz"))
        self.mu, self.sd, self.nov_thr = g["mu"], g["sd"], float(g["threshold"])
        self.ref = g["ref"].astype(np.float32); self.ref_sq = (self.ref ** 2).sum(1)
        self.known = {tuple(s) for s in json.load(open(os.path.join(model_dir, "known_shapes.json")))["known_grid_shapes"]}

    def embed(self, x, p=None):
        p = self.p if p is None else p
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
            logits = sum(self.embed(x, p) @ p["head_w"].T + p["head_b"] for p in self.members) / len(self.members)
            z = logits / self.T; z = np.exp(z - z.max(1, keepdims=True)); P.append(z / z.sum(1, keepdims=True))
            E.append(sum(self.embed(np.ascontiguousarray(np.rot90(x, k, (2, 3)))) for k in range(4)) / 4)
        P, E = np.concatenate(P), np.concatenate(E)
        q = (E - self.mu) / self.sd
        d2 = np.maximum((q ** 2).sum(1)[:, None] - 2 * q @ self.ref.T + self.ref_sq[None], 0)
        nov = np.sqrt(np.sort(d2, 1)[:, :10]).mean(1)
        return P, nov

    def defect_types(self, raw_maps, bs=128):
        """Per-type probabilities from the multi-label model (None if not installed) and the types over threshold."""
        if self.ml is None: return None, None
        x = to_array(np.stack([resize_ml(m) for m in raw_maps]))
        def probs(p):
            out = 0
            for k in range(self.ml_views):
                xr = np.ascontiguousarray(np.rot90(x, k, (2, 3)))
                L = np.concatenate([self.embed(xr[i:i + bs], p) @ p["head_w"].T + p["head_b"] for i in range(0, len(x), bs)])
                out = out + 1 / (1 + np.exp(-L))
            return out / self.ml_views
        Q = probs(self.ml)
        if self.ml2 is not None:
            Q = (1 - self.ml2_w) * Q + self.ml2_w * probs(self.ml2)
        return Q, Q >= self.ml_thr

    def defect_score(self, raw_maps, P, bs=128):
        """Same as wt_infer.Triage.defect_score."""
        from wt_shape_np import features
        F = np.stack([features(m) for m in raw_maps]); s = self.checker.proba(np.hstack([P, F]))
        if not self.check2: return s
        from wt_scan import scan
        hit = np.flatnonzero(s >= self.check2["gate"]); s = np.zeros(len(s))
        if len(hit):
            x = to_array(np.stack([resize_ml(raw_maps[i]) for i in hit])); G = np.stack([scan(raw_maps[i]) for i in hit]); z = 0
            for p in self.detectors:
                L = np.concatenate([self.embed(x[i:i + bs], p) @ p["head_w"].T + p["head_b"] for i in range(0, len(x), bs)])
                q = np.exp(L - L.max(1, keepdims=True)); z = z + self.checker2.raw(np.hstack([q / q.sum(1, keepdims=True), F[hit], G]))
            s[hit] = 1 / (1 + np.exp(-z / len(self.detectors)))
        return s

    def similar(self, raw_map, k=6):
        """Same as wt_infer.Triage.similar: the k most similar reference wafers (brute-force Euclidean kNN)."""
        if self.bank is None: return []
        x = to_array(resize_ml(raw_map)[None])
        e = self.embed(x, self.ml).astype(np.float64)
        d2 = np.maximum(self.bank_sq - 2 * self.bank["E"].astype(np.float64) @ e[0] + (e[0] ** 2).sum(), 0)
        I = np.argsort(d2, kind="stable")[:k]
        L = self.bank["labels"]
        return [{"map": self.bank["X"][j], "labels": [str(L[t]) for t in np.flatnonzero(self.bank["Y"][j])] or ["none"],
                 "source": str(self.bank["source"][j]), "distance": float(np.sqrt(d2[j]))} for j in I]

    @staticmethod
    def _types(Q, over, i):
        if Q is None: return None
        return [CLASSES[1 + j] for j in np.argsort(-Q[i]) if over[i, j]]

    def triage(self, raw_maps):
        m32 = np.stack([resize32(m) for m in raw_maps])
        P, nov = self.score(m32); pred = P.argmax(1); conf = P.max(1)
        if self.no_review:
            return self._triage_no_review(raw_maps, m32, P, nov)
        Q, over = self.defect_types(raw_maps)
        rows = []
        for i, m in enumerate(raw_maps):
            r = {"index": i, "predicted": CLASSES[pred[i]], "confidence": float(conf[i]), "p_any_defect": float(1 - P[i, 0]),
                 "novelty": float(nov[i]), "needs_human": float(1 - conf[i])}
            t = self._types(Q, over, i)
            if t is not None: r["defect_types"] = " + ".join(t) if t else "none"
            if not (np.asarray(m) == 2).any():
                r.update(route="auto", reason="clean: no failing dies", predicted="clean", needs_human=0.0, p_any_defect=0.0, confidence=1.0)
                if "defect_types" in r: r["defect_types"] = "none"
            elif row_stripe_gap(m) >= STRIPE_GAP:
                r.update(route="human", reason="row stripes: 2 rows fail, 2 pass (pattern not in the label set)", needs_human=1.0)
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

    def _triage_no_review(self, raw_maps, m32, P, nov):
        p_def = 1 - P[:, 0]
        if self.checker is not None:
            s = self.defect_score(raw_maps, P)
            pred = np.where(s >= self.checker_threshold, 1 + P[:, 1:].argmax(1), 0)
        else:
            pred = np.where(p_def >= self.defect_threshold, 1 + P[:, 1:].argmax(1), 0)
        # types are only named on wafers called a defect, and naming them is most of the work, so skip the rest
        hit = np.flatnonzero(pred > 0); Q = over = None
        if self.ml is not None:
            Q = np.zeros((len(raw_maps), len(CLASSES) - 1)); over = Q > 0
            if len(hit): Q[hit], over[hit] = self.defect_types([raw_maps[i] for i in hit])
        rows = []
        for i, m in enumerate(raw_maps):
            c = int(pred[i])
            r = {"index": i, "route": "auto", "predicted": CLASSES[c], "confidence": float(P[i, c]),
                 "p_any_defect": float(p_def[i]), "novelty": float(nov[i]), "needs_human": 0.0, "reason": "model"}
            t = self._types(Q, over, i)
            if t is not None:
                # the checker decides defect or none; the multi-label model names every type present
                r["defect_types"] = (" + ".join(t) if t else CLASSES[c]) if c > 0 else "none"
                if c > 0 and len(t) > 1: r["predicted"] = r["defect_types"]
            if not (np.asarray(m) == 2).any():
                r.update(predicted="clean", reason="clean: no failing dies", p_any_defect=0.0, confidence=1.0)
                if "defect_types" in r: r["defect_types"] = "none"
            elif row_stripe_gap(m) >= STRIPE_GAP:
                r.update(predicted="Row-stripe", reason="row stripes: 2 rows fail, 2 pass (not a trained class)")
            elif tuple(np.asarray(m).shape) not in self.known:
                r.update(predicted="Unknown product", reason="grid size never labelled: the model's call would be a guess")
            elif nov[i] > self.nov_thr:
                r.update(reason="unverified: unlike any labelled map")
            rows.append(r)
        return sorted(rows, key=lambda r: -r["p_any_defect"]), m32
