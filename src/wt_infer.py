"""Inference used by the triage app and the throughput benchmark: raw map -> 32x32 -> calibrated probabilities,
plus the routing rules. Routing, in order:
  1. no failing dies at all            -> auto, "clean"   (the model never saw clean wafers; see summary)
  2. period-4 row stripes             -> human, "row stripes" (found on the 40x40 product, never labelled; see reports/native)
  3. grid size never seen in labels    -> human, "unknown product"
  4. novelty above gate threshold      -> human, "unlike any labelled map"
  5. calibrated confidence < threshold -> human, "low confidence"
  6. otherwise                         -> auto
needs_human = 1 - calibrated confidence (1.0 for rules 2, 3 and 4); the batch is returned sorted by route
(human first) and then by needs_human, highest first."""
import json, os
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from wt_data import to_tensor, CLASSES
from wt_model import Classifier

S = 32


def resize32(m):
    """Nearest-neighbour resize of one raw map (codes 0/1/2, any HxW) to 32x32. Same rule as data prep."""
    m = np.asarray(m); h, w = m.shape
    ri = np.minimum((np.arange(S) + 0.5) * h / S, h - 1).astype(int)
    ci = np.minimum((np.arange(S) + 0.5) * w / S, w - 1).astype(int)
    return m[np.ix_(ri, ci)].astype(np.uint8)


STRIPE_GAP = 0.4


def row_stripe_gap(m):
    """Largest gap in failing share between rows (y+phase) % 4 in {0,1} and the other rows, over the 4 phases.
    Striped maps of the 40x40 product score 0.5-0.9; other maps of that product almost all score under 0.2."""
    m = np.asarray(m); w = (m > 0).sum(1); f = (m == 2).sum(1); r = np.flatnonzero(w > 0)
    if len(r) < 8: return 0.0
    fr = f[r] / w[r]; best = 0.0
    for ph in range(4):
        a = ((r + ph) % 4) < 2
        if a.all() or (~a).all(): continue
        best = max(best, float(fr[a].mean() - fr[~a].mean()))
    return best


class Triage:
    """no_review=True: nothing goes to a human. A second-stage checker (CNN probabilities + full-resolution shape
    features, src/second_stage.py) picks out suspicious wafers and a second check (src/fit_second_check.py) throws out the
    false alarms among them, at a threshold set for a ~1% defect-miss rate; the rules that would send a map to a
    human instead label it ("row stripes", "unknown product") or flag it as unverified."""
    def __init__(self, model_dir, no_review=False):
        c = json.load(open(os.path.join(model_dir, "calibration.json")))
        self.members = []
        for f in c.get("members", ["model.pt"]):
            mdl = Classifier(); mdl.load_state_dict(torch.load(os.path.join(model_dir, f), weights_only=True)); mdl.eval()
            self.members.append(mdl)
        self.model = self.members[0]   # embedding for the novelty gate comes from the first member
        self.no_review = no_review
        self.defect_threshold = float(c["no_review"]["defect_threshold"]) if no_review else None
        # multi-label model (optional): every defect type present on a wafer, for overlapping signatures
        self.ml = None
        if "multilabel" in c:
            from ml_data import resize as resize_ml
            mc = c["multilabel"]; self.ml = Classifier(n_classes=8)
            self.ml.load_state_dict(torch.load(os.path.join(model_dir, mc["file"]), weights_only=True)); self.ml.eval()
            self.ml_thr = np.array([mc["thresholds"][k] for k in CLASSES[1:]]); self._resize_ml = resize_ml
            # optional second type model averaged in (weight w): names mixed defects drawn in other styles
            self.ml2, self.ml2_w = None, 0.0
            if "ensemble" in mc:
                self.ml2 = Classifier(n_classes=8); self.ml2_w = float(mc["ensemble"]["weight"])
                self.ml2.load_state_dict(torch.load(os.path.join(model_dir, mc["ensemble"]["file"]), weights_only=True)); self.ml2.eval()
            # optional test-time views: average each model's probabilities over the first n 90-degree turns of the map
            self.ml_views = int(mc.get("views", 1))
        self.bank = None
        bp = os.path.join(model_dir, "similar_bank.npz")
        if self.ml is not None and os.path.exists(bp):
            b = np.load(bp, allow_pickle=False); self.bank = {k: b[k] for k in b.files}
            self.bank_nn = NearestNeighbors(n_neighbors=6).fit(self.bank["E"])
        self.checker = None
        if no_review and "checker" in c["no_review"]:
            # second-stage checker (sklearn gradient boosting). It is a pickle, so it is loaded only if its hash
            # matches the one recorded next to it.
            import hashlib, pickle
            ck = c["no_review"]["checker"]; raw = open(os.path.join(model_dir, ck["file"]), "rb").read()
            if hashlib.sha256(raw).hexdigest() != ck["sha256"]:
                raise ValueError("checker.pkl does not match the sha256 in calibration.json")
            self.checker, self.checker_threshold = pickle.loads(raw), float(ck["threshold"])
            # second check on the wafers the first one finds suspicious (fit_second_check.py); checker_threshold then
            # applies to its score
            self.check2 = c["no_review"].get("second_check")
            if self.check2:
                raw = open(os.path.join(model_dir, self.check2["file"]), "rb").read()
                if hashlib.sha256(raw).hexdigest() != self.check2["sha256"]:
                    raise ValueError("checker2.pkl does not match the sha256 in calibration.json")
                self.checker2, self.checker_threshold, self.detectors = pickle.loads(raw), float(self.check2["threshold"]), []
                for f in self.check2["detectors"]:
                    mdl = Classifier(); mdl.load_state_dict(torch.load(os.path.join(model_dir, f), weights_only=True)); mdl.eval(); self.detectors.append(mdl)
        self.T, self.auto_threshold = float(c["temperature"]), float(c["auto_accept_confidence"])
        self.calib = c
        g = np.load(os.path.join(model_dir, "novelty_ref.npz"))
        self.mu, self.sd, self.nov_thr = g["mu"], g["sd"], float(g["threshold"])
        self.nn = NearestNeighbors(n_neighbors=10).fit(g["ref"])
        self.known = {tuple(s) for s in json.load(open(os.path.join(model_dir, "known_shapes.json")))["known_grid_shapes"]}

    def score(self, maps32, bs=1024):
        P, E = [], []
        with torch.no_grad():
            for i in range(0, len(maps32), bs):
                x = to_tensor(maps32[i:i + bs])
                logits = sum(m(x) for m in self.members) / len(self.members)
                P.append(torch.softmax(logits / self.T, 1))
                E.append(sum(self.model.embed(torch.rot90(x, k, (2, 3))) for k in range(4)) / 4)
        P, E = torch.cat(P).numpy(), torch.cat(E).numpy()
        nov = self.nn.kneighbors((E - self.mu) / self.sd)[0].mean(1)
        return P, nov

    def defect_types(self, raw_maps):
        """Per-type probabilities from the multi-label model (None if not installed) and the types over threshold."""
        if self.ml is None: return None, None
        x = to_tensor(np.stack([self._resize_ml(np.asarray(m)) for m in raw_maps]))
        def probs(model):
            return sum(torch.sigmoid(torch.cat([model(torch.rot90(x[i:i + 1024], k, (2, 3))) for i in range(0, len(x), 1024)])).numpy()
                       for k in range(self.ml_views)) / self.ml_views
        with torch.no_grad():
            Q = probs(self.ml)
            if self.ml2 is not None:
                Q = (1 - self.ml2_w) * Q + self.ml2_w * probs(self.ml2)
        return Q, Q >= self.ml_thr

    def defect_score(self, raw_maps, P):
        """No-reviewer defect score per map, compared with checker_threshold. Below the gate of the first check it is 0."""
        from wt_shape import features
        F = np.stack([features(m) for m in raw_maps]); s = self.checker.predict_proba(np.hstack([P, F]))[:, 1]
        if not self.check2: return s
        from ml_data import resize
        from wt_scan import scan
        hit = np.flatnonzero(s >= self.check2["gate"]); s = np.zeros(len(s))
        if len(hit):
            x = to_tensor(np.stack([resize(np.asarray(raw_maps[i])) for i in hit])); G = np.stack([scan(raw_maps[i]) for i in hit]); z = 0
            for det in self.detectors:
                with torch.no_grad(): q = torch.cat([torch.softmax(det(x[i:i + 1024]), 1) for i in range(0, len(x), 1024)]).numpy()
                z = z + self.checker2.decision_function(np.hstack([q, F[hit], G]))
            s[hit] = 1 / (1 + np.exp(-z / len(self.detectors)))
        return s

    def similar(self, raw_map, k=6):
        """The k most similar reference wafers with confirmed labels (multi-label model embedding)."""
        if self.bank is None: return []
        x = to_tensor(self._resize_ml(np.asarray(raw_map))[None])
        with torch.no_grad(): e = self.ml.embed(x).numpy()
        d, I = self.bank_nn.kneighbors(e, n_neighbors=k)
        L = self.bank["labels"]
        return [{"map": self.bank["X"][j], "labels": [str(L[t]) for t in np.flatnonzero(self.bank["Y"][j])] or ["none"],
                 "source": str(self.bank["source"][j]), "distance": float(dd)} for dd, j in zip(d[0], I[0])]

    @staticmethod
    def _types(Q, over, i):
        if Q is None: return None
        return [CLASSES[1 + j] for j in np.argsort(-Q[i]) if over[i, j]]

    def triage(self, raw_maps):
        m32 = np.stack([resize32(m) for m in raw_maps])
        P, nov = self.score(m32); pred = P.argmax(1); conf = P.max(1)
        Q, over = self.defect_types(raw_maps)
        if self.no_review:
            return self._triage_no_review(raw_maps, m32, P, nov, Q, over)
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

    def _triage_no_review(self, raw_maps, m32, P, nov, Q=None, over=None):
        p_def = 1 - P[:, 0]
        if self.checker is not None:
            s = self.defect_score(raw_maps, P)
            pred = np.where(s >= self.checker_threshold, 1 + P[:, 1:].argmax(1), 0)
        else:
            pred = np.where(p_def >= self.defect_threshold, 1 + P[:, 1:].argmax(1), 0)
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
