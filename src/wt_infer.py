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
    def __init__(self, model_dir):
        self.model = Classifier()
        self.model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), weights_only=True)); self.model.eval()
        c = json.load(open(os.path.join(model_dir, "calibration.json")))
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
                P.append(torch.softmax(self.model(x) / self.T, 1))
                E.append(sum(self.model.embed(torch.rot90(x, k, (2, 3))) for k in range(4)) / 4)
        P, E = torch.cat(P).numpy(), torch.cat(E).numpy()
        nov = self.nn.kneighbors((E - self.mu) / self.sd)[0].mean(1)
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
