"""Synthetic wafer-map generator: draws every WM-811K defect pattern (and mixtures of them, MixedWM38-style) on
wafers of varying grid size, die aspect ratio, edge exclusion, flat/notch and background noise, with exact labels.

Maps use the WM-811K codes: 0 = off wafer, 1 = good die, 2 = failing die. Nothing here is derived from WM-811K or
MixedWM38 data: every map is drawn from the geometric rules below, so the output carries no third-party licence.

    from synth_wafer import Generator
    g = Generator(seed=1)
    m, labels, params = g.wafer(["Edge-Loc", "Scratch"])    # m: (H, W) uint8; labels: sorted defect types

Knobs (all optional, per call or per Generator): grid=(H, W) or None (random), noise=background fail rate or None
(random), contrast=pattern fill rate or None (random), edge_excl=dies or None, flat=True/False/None.
`params` records every value drawn, so failures can be traced back to the setting that caused them."""
import numpy as np

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
CLASSES = ["none"] + DEFECTS
# Types that can be drawn together (MixedWM38 rule: Near-full and Random only occur alone; a centre blob and a
# donut, or a local edge cluster and a full edge ring, describe the same region and are not combined).
MIXABLE = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Scratch"]
EXCLUSIVE = [{"Center", "Donut"}, {"Edge-Loc", "Edge-Ring"}]


def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


class Generator:
    def __init__(self, seed=0, grid_range=(18, 100), aspect_range=(0.75, 1.35), noise_range=(0.003, 0.12),
                 contrast_range=(0.5, 1.0), flat_prob=0.4):
        self.rng = np.random.default_rng(seed)
        self.grid_range, self.aspect_range = grid_range, aspect_range
        self.noise_range, self.contrast_range, self.flat_prob = noise_range, contrast_range, flat_prob

    # ---------------------------------------------------------------- wafer outline and background
    def _outline(self, grid, edge_excl, flat):
        rng = self.rng
        if grid is None:
            W = int(round(_loguniform(rng, *self.grid_range)))
            H = int(np.clip(round(W * rng.uniform(*self.aspect_range)), self.grid_range[0], int(self.grid_range[1] * 1.2)))
        else:
            H, W = grid
        if edge_excl is None:
            edge_excl = float(rng.choice([0.0, 0.0, 0.5, 1.0, 1.5]))
        if flat is None:
            flat = rng.random() < self.flat_prob
        yy, xx = np.mgrid[0:H, 0:W]
        # die-centre coordinates scaled so the wafer is the unit disc (dies may be non-square: H != W)
        y = (yy + 0.5 - H / 2) / (H / 2); x = (xx + 0.5 - W / 2) / (W / 2)
        r = np.hypot(x, y); th = np.arctan2(y, x)
        excl = edge_excl / (min(H, W) / 2)
        on = r <= 1 - excl
        flat_angle, flat_depth = None, 0.0
        if flat:
            flat_angle = float(rng.choice([0.5, 1.0, 1.5, 0.0]) * np.pi + rng.normal(0, 0.03))
            flat_depth = float(rng.uniform(0.04, 0.12))
            on &= (x * np.cos(flat_angle) + y * np.sin(flat_angle)) < 1 - flat_depth
        # partial dies at the rim: real maps drop some rim dies, giving a ragged edge
        rim = on & (r > 1 - excl - 2.0 / min(H, W))
        on &= ~(rim & (rng.random((H, W)) < rng.uniform(0, 0.35)))
        return dict(H=H, W=W, x=x, y=y, r=r, th=th, on=on, rmax=1 - excl, die=2.0 / min(H, W)), \
            dict(grid=[H, W], edge_excl=edge_excl, flat=bool(flat), flat_angle=flat_angle, flat_depth=flat_depth)

    def _smooth_field(self, g, n=4, scale=1.0):
        """Low-frequency random field in [-1, 1] (sum of random plane waves) for organic shapes and uneven noise."""
        rng = self.rng; f = np.zeros_like(g["x"])
        for _ in range(n):
            k = rng.uniform(1, 4) * scale; a = rng.uniform(0, 2 * np.pi); ph = rng.uniform(0, 2 * np.pi)
            f += np.cos(k * (g["x"] * np.cos(a) + g["y"] * np.sin(a)) * np.pi + ph)
        return f / n

    def _wobble(self, g, amp):
        """Angle-dependent radius jitter so rings and blobs are not perfect circles."""
        rng = self.rng; w = np.zeros_like(g["th"])
        for k in (2, 3, 5):
            w += rng.normal(0, amp / k) * np.cos(k * g["th"] + rng.uniform(0, 2 * np.pi))
        return w

    # ---------------------------------------------------------------- pattern masks (probability of failing)
    def _pattern(self, kind, g, fill):
        rng = self.rng; r, th, rm = g["r"] / g["rmax"], g["th"], 1.0
        P = np.zeros_like(r); p = {}
        if kind == "Center":
            rc = max(rng.uniform(0.1, 0.38), 2.0 * g["die"]); cx, cy = rng.normal(0, 0.05, 2)
            d = np.hypot(g["x"] - cx, g["y"] - cy) / g["rmax"] + self._wobble(g, 0.06)
            P = fill * np.clip((rc - d) / (0.25 * rc) + 1, 0, 1); p = dict(radius=rc)
        elif kind == "Donut":
            r1 = rng.uniform(0.15, 0.45); w = max(rng.uniform(0.1, 0.3), 2.0 * g["die"]); cover = rng.uniform(0.7, 1.0)
            rr = r + self._wobble(g, 0.05); start = rng.uniform(-np.pi, np.pi)
            ang = ((th - start) % (2 * np.pi)) < cover * 2 * np.pi
            P = fill * ((rr > r1) & (rr < r1 + w) & ang); p = dict(inner=r1, width=w, coverage=cover)
        elif kind == "Edge-Ring":
            w = max(rng.uniform(0.04, 0.15), 1.2 * g["die"]); cover = rng.uniform(0.85, 1.0); start = rng.uniform(-np.pi, np.pi)
            ang = ((th - start) % (2 * np.pi)) < cover * 2 * np.pi
            P = fill * ((r + self._wobble(g, 0.02) > rm - w) & ang); p = dict(width=w, coverage=cover)
        elif kind == "Edge-Loc":
            w = max(rng.uniform(0.06, 0.35), 3.0 * g["die"]); span = rng.uniform(0.4, 1.6); c = rng.uniform(-np.pi, np.pi)
            dth = np.abs((th - c + np.pi) % (2 * np.pi) - np.pi)
            depth = w * np.clip(1 - (dth / (span / 2)) ** 2, 0, 1)       # deepest in the middle of the arc
            P = fill * ((r + self._wobble(g, 0.03) > rm - depth) & (depth > 0)); p = dict(depth=w, span_rad=span)
        elif kind == "Loc":
            k = rng.integers(1, 4); rc = rng.uniform(0.15, 0.65); ang = rng.uniform(-np.pi, np.pi)
            cx, cy = rc * np.cos(ang), rc * np.sin(ang); size = max(rng.uniform(0.07, 0.22), 2.0 * g["die"])
            for _ in range(k):          # a few overlapping blobs make an irregular cluster
                ox, oy = rng.normal(0, size * 0.5, 2); s = size * rng.uniform(0.6, 1.0)
                d = np.hypot(g["x"] - cx - ox, g["y"] - cy - oy) / g["rmax"]
                P = np.maximum(P, fill * np.clip((s - d) / (0.3 * s) + 1, 0, 1))
            p = dict(centre_r=rc, size=size, blobs=int(k))
        elif kind == "Near-full":
            base = rng.uniform(0.75, 0.97); P = np.full_like(r, base)
            if rng.random() < 0.5:      # often one good region remains
                c = rng.uniform(-np.pi, np.pi); dth = np.abs((th - c + np.pi) % (2 * np.pi) - np.pi)
                P = np.where((dth < rng.uniform(0.3, 1.2)) & (r > rng.uniform(0.3, 0.8)), base * 0.15, P)
            p = dict(rate=base)
        elif kind == "Random":
            rate = rng.uniform(0.18, 0.5); f = self._smooth_field(g, 6, 1.5)
            P = np.clip(rate * (1 + 0.5 * f), 0, 1); p = dict(rate=rate)
        elif kind == "Scratch":
            P, p = self._scratch(g, fill)
        return P, p

    def _scratch(self, g, fill):
        rng = self.rng; H, W = g["H"], g["W"]
        n = 1 if rng.random() < 0.8 else int(rng.integers(2, 4))
        P = np.zeros((H, W)); total = 0.0
        for _ in range(n):
            L = rng.uniform(0.6, 1.6)                       # in wafer radii
            a0 = rng.uniform(0, 2 * np.pi); rc = rng.uniform(0, 0.75)
            px, py = rc * np.cos(a0), rc * np.sin(a0)
            d = rng.uniform(0, 2 * np.pi); curv = rng.normal(0, 1.2) if rng.random() < 0.6 else 0.0
            width = float(rng.choice([0.0, 0.0, 0.5, 1.0])) if min(H, W) >= 45 else 0.0         # extra half-width in dies
            gap = rng.uniform(0, 0.2)                      # share of skipped steps (broken scratch)
            step = 0.4 / max(H, W); s = 0.0
            while s < L:
                if rng.random() >= gap:
                    i = int((py + 1) * H / 2); j = int((px + 1) * W / 2)
                    wi = int(np.ceil(width))
                    for di in range(-wi, wi + 1):
                        for dj in range(-wi, wi + 1):
                            if 0 <= i + di < H and 0 <= j + dj < W and di * di + dj * dj <= width * width + 0.01:
                                P[i + di, j + dj] = fill
                d += curv * step; px += np.cos(d) * step; py += np.sin(d) * step; s += step
                if np.hypot(px, py) > 1.02: break
            total += s
        return P, dict(n_scratches=n, length=total)

    # ---------------------------------------------------------------- public API
    def wafer(self, types=(), grid=None, noise=None, contrast=None, edge_excl=None, flat=None):
        rng = self.rng; types = sorted(set(types))
        g, params = self._outline(grid, edge_excl, flat)
        bg = _loguniform(rng, *self.noise_range) if noise is None else float(noise)
        # uneven background: smooth field plus mild edge fall-off, as on real good wafers
        field = 1 + 0.6 * self._smooth_field(g, 3)
        edge_boost = 1 + rng.uniform(0, 1.0) * np.clip((g["r"] / g["rmax"] - 0.85) / 0.15, 0, 1)
        Pf = np.clip(bg * field * edge_boost, 0, 1)
        # a few tiny clusters on a good wafer are normal (particles), not a pattern
        for _ in range(rng.poisson(0.7)):
            i, j = rng.integers(0, g["H"]), rng.integers(0, g["W"])
            Pf[max(i - 1, 0):i + 1, max(j - 1, 0):j + 1] = np.maximum(Pf[max(i - 1, 0):i + 1, max(j - 1, 0):j + 1], 0.5)
        pats = {}
        for t in types:
            fill = rng.uniform(*self.contrast_range) if contrast is None else float(contrast)
            P, p = self._pattern(t, g, fill); p["fill"] = fill; pats[t] = p
            Pf = 1 - (1 - Pf) * (1 - P)                     # independent failure causes
        fail = rng.random(Pf.shape) < Pf
        m = np.where(g["on"], np.where(fail, 2, 1), 0).astype(np.uint8)
        params.update(noise=bg, types=types, patterns=pats, n_die=int(g["on"].sum()), n_fail=int((m == 2).sum()))
        return m, types, params

    def random_types(self, p_mixed=0.0):
        """One class drawn uniformly from the 9 (none + 8 defects); with probability p_mixed a 2-4 type mixture."""
        rng = self.rng
        if rng.random() < p_mixed:
            k = int(rng.choice([2, 2, 2, 3, 3, 4]))
            while True:
                t = set(rng.choice(MIXABLE, k, replace=False).tolist())
                if not any(e <= t for e in EXCLUSIVE): return sorted(t)
        c = CLASSES[rng.integers(0, 9)]
        return [] if c == "none" else [c]


def resize(m, s):
    """Nearest-neighbour resize to s x s (same rule as ml_data.resize and wt_infer_np)."""
    h, w = m.shape
    ri = np.minimum((np.arange(s) + 0.5) * h / s, h - 1).astype(int); ci = np.minimum((np.arange(s) + 0.5) * w / s, w - 1).astype(int)
    return m[np.ix_(ri, ci)]
