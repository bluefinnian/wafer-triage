"""Trend alerts: is a defect type showing up on more wafers than usual, for a product or a tester?

For every group (all wafers, each product, each tester) and every defect type, the newest lot (or the newest
WINDOW lots) is compared with the BASELINE lots before it in the same group:
  k of n wafers in the window carry the type, the baseline rate is p0 (smoothed: (k0 + 0.5) / (n0 + 1)).
  Alert when the one-sided binomial tail P(X >= k | n, p0) < ALPHA, k >= MIN_COUNT and k/n >= RATIO * p0.
A lot smaller than min_window_wafers is pooled with the lots just before it (at most max_window lots).
ALPHA is split over the tests run at each step (Bonferroni), so many groups and types do not inflate false alarms.
"New pattern" candidates are wafers the tool could not place: unverified (unlike any labelled map), row stripes,
unknown products, or reviewer labels "New pattern". Standard library only."""
import math, collections

TYPES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
CFG = {"window": 1, "min_window_wafers": 10, "max_window": 3, "baseline": 20, "min_baseline_lots": 5, "alpha": 0.01, "min_count": 3, "ratio": 2.0}


def binom_tail(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p), in log space."""
    if k <= 0: return 1.0
    if p <= 0: return 0.0
    if p >= 1: return 1.0
    lp, lq = math.log(p), math.log1p(-p); s = -math.inf
    for i in range(k, n + 1):
        t = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        s = max(s, t) + math.log1p(math.exp(-abs(s - t))) if s > -math.inf else t
    return math.exp(s)


def _types(r):
    t = r.get("defect_types") or r.get("call") or r.get("predicted") or ""
    return {x.strip() for x in t.split("+") if x.strip() in TYPES}


def _lots(rows):
    """Lots in time order (first wafer's start_time), each with its wafers."""
    by = collections.OrderedDict()
    for r in sorted(rows, key=lambda r: (r.get("start_time") or "", r.get("id", 0))):
        by.setdefault(r.get("lot") or "(no lot)", []).append(r)
    return list(by.items())


def check_group(lots, cfg=CFG, n_tests=1):
    """Alerts for the newest window of one group's lot sequence."""
    w, b = cfg["window"], cfg["baseline"]
    # small lots: widen the window backwards until it holds min_window_wafers (at most max_window lots)
    while w < cfg["max_window"] and sum(len(ws) for _, ws in lots[-w:]) < cfg["min_window_wafers"]: w += 1
    if len(lots) < w + cfg["min_baseline_lots"]: return []
    cur = [r for _, ws in lots[-w:] for r in ws]; base = [r for _, ws in lots[-w - b:-w] for r in ws]
    out = []
    for t in TYPES:
        k = sum(t in _types(r) for r in cur); n = len(cur); k0 = sum(t in _types(r) for r in base); n0 = len(base)
        p0 = (k0 + 0.5) / (n0 + 1); pv = binom_tail(k, n, p0)
        if k >= cfg["min_count"] and k / n >= cfg["ratio"] * p0 and pv < cfg["alpha"] / n_tests:
            out.append({"defect_type": t, "lots": [l for l, _ in lots[-w:]], "wafers": n, "with_type": k, "rate": k / n,
                        "baseline_rate": k0 / max(n0, 1), "baseline_lots": len(lots[-w - b:-w]), "p_value": pv})
    return out


def groups(rows):
    g = {("all", "all"): rows}
    for key in ("product", "tester"):
        for v in {r.get(key) for r in rows if r.get(key)}: g[(key, v)] = [r for r in rows if r.get(key) == v]
    return g


def compute_alerts(rows, cfg=CFG, product_cfg=None):
    """product_cfg(product) -> settings for that product's own alerts (per-product settings); others use cfg."""
    G = groups(rows); n_tests = max(1, len(G) * len(TYPES)); alerts = []
    for (kind, val), rs in G.items():
        c = product_cfg(val) if product_cfg and kind == "product" else cfg
        for a in check_group(_lots(rs), c, n_tests): alerts.append(dict(a, group=kind, value=val))
    recent = [r for _, ws in _lots(rows)[-cfg["baseline"]:] for r in ws]
    cand = [r for r in recent if (r.get("reason") or "").startswith(("unverified", "row stripes", "grid size never")) or "New pattern" in (r.get("defect_types") or "")]
    return {"alerts": sorted(alerts, key=lambda a: a["p_value"]), "lots_in_history": len(_lots(rows)),
            "new_pattern_candidates": [{k: r.get(k) for k in ("lot", "wafer", "product", "tester", "reason", "call", "defect_types")} for r in cand[:200]],
            "settings": cfg}


def scan(rows, cfg=CFG, n_tests=None):
    """Run the alert rule lot by lot over one group's history (for validation and the trend page).
    n_tests: number of tests the alpha is split over (default: the defect types of this one group)."""
    out = []; lots = _lots(rows); n_tests = n_tests or len(TYPES)
    for i in range(cfg["window"] + cfg["min_baseline_lots"], len(lots) + 1):
        for a in check_group(lots[:i], cfg, n_tests): out.append(dict(a, step=i - 1))
    return out
