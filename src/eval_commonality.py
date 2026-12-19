"""How well does commonality analysis find a bad tool, and how often does it point at an innocent one?

Uses the demo history's real WM-811K calls (360 lots, 8,321 wafers) with fresh SIMULATED routes each trial (the same
8-step flow as build_demo_routes.py, no planted cause).
  - Null: no cause added. Count analyses (one per defect type) that name any suspect: false leads.
  - Planted: one random tool or chamber goes bad for a stretch of `bad_lots` consecutive lots. In the lots that ran
    on it during that stretch, each wafer gains the defect type with probability q. Found = the top suspect is the
    bad tool (or its chamber, or the bad chamber's tool). Wrong = any suspect that is not the bad tool.
    Run on the whole history with the stretch anywhere, and on the newest 60 lots when the stretch is the newest 40.
Writes reports/commonality_eval.json."""
import os, sys, json, random, collections, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results_store import Store
import commonality, trends
from build_demo_routes import FLOW

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sim_routes(lots, testers, rng):
    R = {}
    for l in lots:
        R[l] = [(s, rng.choice(t), rng.choice(c) if c else "", a) for s, a, t, c in FLOW] + [("Probe test", testers[l], "", "Test")]
    return R


def main(trials=200):
    rng = random.Random(7)
    rows = Store(f"{ROOT}/app/demo_history.sqlite").rows()
    # the demo's own simulated scratch lots would act as a real cause here; leave them out
    rows = [dict(r) for r in rows if "simulated scratch" not in (r.get("source") or "")]
    order = [l for l, _ in trends._lots(rows)]; testers = {r["lot"]: r["tester"] for r in rows}
    out = {"trials": trials, "lots": len(order), "wafers": len(rows), "note": __doc__}
    # null
    fl = collections.Counter(); n = 0
    for _ in range(trials // 4):
        R = sim_routes(order, testers, rng)
        for t, res in commonality.analyse_all(rows, R).items():
            n += 1; fl[t] += bool(res["suspects"])
    out["null"] = {"analyses": n, "with_any_suspect": sum(fl.values()), "false_lead_rate": sum(fl.values()) / n, "by_type": dict(fl)}
    print("null", out["null"])
    # planted
    out["planted"] = []
    for bad_lots, recent in ((40, False), (120, False), (40, True)):
        for q in (0.1, 0.2, 0.3):
            stats = collections.Counter()
            for i in range(trials):
                t = ["Scratch", "Center", "Edge-Loc", "Loc", "Edge-Ring", "Donut"][i % 6]
                R = sim_routes(order, testers, rng)
                s, a, tools, chs = rng.choice(FLOW); tool = rng.choice(tools); ch = rng.choice(chs) if chs and rng.random() < 0.5 else ""
                start = len(order) - bad_lots if recent else rng.randrange(0, len(order) - bad_lots + 1); window = set(order[start:start + bad_lots])
                hit = {l for l in window if any(st == s and tl == tool and (not ch or c == ch) for st, tl, c, _ in R[l])}
                rr = []
                for r in rows:
                    if r["lot"] in hit and t not in r["defect_types"] and rng.random() < q:
                        r = dict(r); r["defect_types"] = t if r["defect_types"] == "none" else r["defect_types"] + " + " + t
                    rr.append(r)
                if recent: keep = set(order[-60:]); rr = [r for r in rr if r["lot"] in keep]
                res = commonality.analyse(rr, R, t)
                ok = lambda c: c["step"] == s and c["tool"] == tool and (not c["chamber"] or not ch or c["chamber"] == ch)
                sus = res["suspects"]
                stats["found"] += bool(sus) and ok(sus[0]); stats["any_wrong"] += any(not ok(c) for c in sus)
            row = {"bad_lots": bad_lots, "analysed": "newest 60 lots (problem is current)" if recent else "whole history (360 lots)", "added_rate": q, "found_top": stats["found"] / trials, "any_wrong_suspect": stats["any_wrong"] / trials}
            out["planted"].append(row); print(row)
    json.dump(out, open(f"{ROOT}/reports/commonality_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
