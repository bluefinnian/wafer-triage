"""Commonality analysis: which tool or chamber do the wafers with a defect type have in common?

Input:
  - the history store's wafer rows (lot, defect_types, ...), as results_store.Store.rows() returns them
  - a route table from the fab's MES: one row per lot and process step, with the tool (and optionally the chamber)
    that lot ran on. CSV columns: lot, step, tool[, chamber][, area]. `area` is optional; without it the process
    area (CMP, Etch, ...) is guessed from the step name.

For a defect type, every (step, tool) and (step, tool, chamber) is a candidate. For each, the share of wafers with
the type among wafers that ran on it is compared with the share among all other wafers at that step.
Wafers in one lot share a route, so they are not independent. Two one-sided tests must both agree (the larger
p-value is used): a quasi-binomial z-test on wafers whose variance is inflated by the lot-to-lot spread of the
type's rate (dispersion phi, at least 1), and a hypergeometric test on lots that clearly carry the type (2+ such wafers and at least twice the overall rate). p-values are
Bonferroni-corrected over all candidates. A suspect needs p_adj < alpha, at least min_count wafers with the type and
at least `ratio` times the rate of the other tools.
Candidates whose lots almost coincide (Jaccard overlap >= 0.8) cannot be told apart with this data; they are reported as
"confounded with" each other. Correlation is not cause: a suspect is a place to look, not a verdict.
Standard library only."""
import csv, io, math, collections
import process_causes

CFG = {"alpha": 0.01, "min_count": 3, "ratio": 1.5, "min_lots": 3, "overlap": 0.8}


def read_routes(src):
    """Route CSV (path, file object or text) -> {lot: [(step, tool, chamber, area), ...]}."""
    if isinstance(src, str) and "\n" not in src: f = open(src, newline="")
    elif isinstance(src, (bytes, str)): f = io.StringIO(src.decode() if isinstance(src, bytes) else src)
    else: f = io.TextIOWrapper(src, encoding="utf-8") if "b" in getattr(src, "mode", "") else src
    rd = csv.DictReader(f); cols = {c.strip().lower(): c for c in (rd.fieldnames or [])}
    miss = [c for c in ("lot", "step", "tool") if c not in cols]
    if miss: raise ValueError("route table needs columns lot, step, tool (missing: %s)" % ", ".join(miss))
    out = collections.defaultdict(list)
    for r in rd:
        g = lambda c: (r.get(cols[c]) or "").strip() if c in cols else ""
        if not g("lot") or not g("step") or not g("tool"): continue
        out[g("lot")].append((g("step"), g("tool"), g("chamber"), g("area") or process_causes.area_of_step(g("step")) or ""))
    return dict(out)


def _has(r, t):
    s = r.get("defect_types") or r.get("call") or r.get("predicted") or ""
    return t in {x.strip() for x in s.split("+")}


def _ztail(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def _hyper_tail(k, K, n, N):
    """P(X >= k), X ~ Hypergeometric: n of N lots drawn, K of N lots have the type."""
    lc = lambda a, b: math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)
    tot = lc(N, n); s = 0.0
    for i in range(max(k, 0), min(K, n) + 1):
        if n - i <= N - K: s += math.exp(lc(K, i) + lc(N - K, n - i) - tot)
    return min(1.0, s)


def analyse(rows, routes, defect_type, cfg=CFG):
    """Rank tools/chambers for one defect type. Returns a dict with suspects (significant, best first),
    all candidates, dispersion and counts. Only lots present in both the history and the routes are used."""
    lots = collections.OrderedDict()
    for r in rows:
        if str(r.get("lot")) in routes: lots.setdefault(str(r.get("lot")), []).append(r)
    kn = {l: (sum(_has(r, defect_type) for r in ws), len(ws)) for l, ws in lots.items()}
    K = sum(k for k, _ in kn.values()); N = sum(n for _, n in kn.values())
    res = {"defect_type": defect_type, "lots": len(kn), "wafers": N, "with_type": K, "rate": K / N if N else 0.0,
           "lots_without_route": len({str(r.get("lot")) for r in rows} - set(routes)), "suspects": [], "candidates": [],
           "usual_areas": process_causes.areas_for(defect_type)}
    if K == 0 or len(kn) < 2: res["phi"] = 1.0; return res
    p = K / N
    phi = sum((k - n * p) ** 2 / (n * p * (1 - p)) for k, n in kn.values()) / (len(kn) - 1) if p < 1 else 1.0
    phi = max(1.0, phi); res["phi"] = phi
    # a lot "has" the type when at least 2 of its wafers carry it and its rate is at least twice the overall rate
    heavy = {l for l, (k, n) in kn.items() if k >= 2 and k / n >= 2 * p}; res["lots_with_type"] = len(heavy)

    # candidates: (step, tool) and, where chambers are given, (step, tool, chamber)
    cand = collections.defaultdict(set); area = {}; step_lots = collections.defaultdict(set)
    for l in kn:
        for step, tool, ch, ar in routes[l]:
            step_lots[step].add(l); cand[(step, tool, "")].add(l); area[step] = area.get(step) or ar
            if ch: cand[(step, tool, ch)].add(l)
    out = []
    for (step, tool, ch), L1 in cand.items():
        L0 = step_lots[step] - L1
        K1 = sum(kn[l][0] for l in L1); N1 = sum(kn[l][1] for l in L1)
        K0 = sum(kn[l][0] for l in L0); N0 = sum(kn[l][1] for l in L0)
        if not N1 or not N0: continue
        pp = (K1 + K0) / (N1 + N0); p1, p0 = K1 / N1, K0 / N0
        se = math.sqrt(phi * pp * (1 - pp) * (1 / N1 + 1 / N0)) if 0 < pp < 1 else 0
        pw = _ztail((p1 - p0) / se) if se > 0 else 1.0
        a1 = len(L1 & heavy); a0 = len(L0 & heavy)
        pl = _hyper_tail(a1, a1 + a0, len(L1), len(L1) + len(L0))
        pv = max(pw, pl)   # must stand out both in wafers (allowing for lot spread) and in lots
        out.append({"step": step, "area": area.get(step, ""), "tool": tool, "chamber": ch,
                    "name": f"{step}: {tool}" + (f" chamber {ch}" if ch else ""),
                    "lots": len(L1), "lots_with_type": a1, "p_wafers": pw, "p_lots": pl, "wafers": N1, "with_type": K1,
                    "rate": p1, "rate_elsewhere": p0, "ratio": p1 / p0 if p0 > 0 else math.inf, "p_value": pv, "_lots": L1})
    m = max(1, len(out))
    for c in out:
        c["p_adj"] = min(1.0, c["p_value"] * m)
        c["fits_shape"] = c["area"] in res["usual_areas"]
    out.sort(key=lambda c: (c["p_value"], -c["rate"]))
    sus = [c for c in out if c["p_adj"] < cfg["alpha"] and c["with_type"] >= cfg["min_count"] and c["ratio"] >= cfg["ratio"]
           and c["lots_with_type"] >= min(cfg["min_lots"], c["lots"])]
    # a chamber suspect makes its tool redundant when the tool's signal is just that chamber (and vice versa)
    keep = []
    for c in sus:
        same = [d for d in keep if d["step"] == c["step"] and d["tool"] == c["tool"]]
        if same: same[0].setdefault("also", []).append(c["name"]); continue
        keep.append(c)
    for c in keep:
        c["confounded_with"] = [d["name"] for d in out if d is not c and not (d["step"] == c["step"] and d["tool"] == c["tool"])
                                and _overlap(c["_lots"], d["_lots"]) >= cfg["overlap"] and d["rate"] >= c["rate_elsewhere"] * cfg["ratio"]][:5]
    for c in out: c.pop("_lots", None)
    res["suspects"] = keep; res["candidates"] = out; res["n_tests"] = m
    return res


def _overlap(a, b):
    """Share of lots the two candidates have in common (Jaccard)."""
    return len(a & b) / max(1, len(a | b))


def analyse_all(rows, routes, types=None, cfg=CFG):
    """Every defect type in turn (Bonferroni is per type). Returns {type: result}."""
    import trends
    return {t: analyse(rows, routes, t, cfg) for t in (types or trends.TYPES)}


def main():
    import argparse, json, sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from results_store import Store
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--history", default=os.environ.get("WT_DB", "runs/history.sqlite"))
    ap.add_argument("--routes", required=True, help="route CSV: lot, step, tool[, chamber][, area]")
    ap.add_argument("--type", action="append", help="defect type(s); default all")
    ap.add_argument("--last-lots", type=int, default=0, help="only the newest N lots of the history")
    ap.add_argument("--json", help="also write the full result here")
    a = ap.parse_args()
    rows = Store(a.history).rows()
    if a.last_lots:
        import trends
        keep = {l for l, _ in trends._lots(rows)[-a.last_lots:]}; rows = [r for r in rows if r.get("lot") in keep]
    R = analyse_all(rows, read_routes(a.routes), a.type)
    for t, r in R.items():
        print(f"{t}: {r['with_type']} of {r['wafers']} wafers in {r['lots']} lots")
        for s in r["suspects"]:
            print(f"  SUSPECT {s['name']} ({s['area'] or 'area unknown'}): {s['with_type']}/{s['wafers']} = {s['rate']:.1%} "
                  f"vs {s['rate_elsewhere']:.1%} elsewhere, p_adj={s['p_adj']:.1e}" + ("  [fits shape]" if s["fits_shape"] else "")
                  + (f"  confounded with {', '.join(s['confounded_with'])}" if s["confounded_with"] else ""))
    if a.json: json.dump(R, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
