"""Build app/demo_routes.csv: a SIMULATED route history for the lots in app/demo_history.sqlite, so the Process causes
page can show commonality analysis before a fab's own MES data arrives. No public wafer-map dataset has route history.

Every lot gets a made-up 8-step flow: a tool (and for some steps a chamber) is drawn at random for each step.
The probe test step uses the lot's simulated tester from the demo history, so the simulated T3 scratch problem is there.
One cause is PLANTED so the page has something to find: lots with many Edge-Loc calls (3 or more wafers) were sent
through Etch tool ETCH-02 chamber B 85% of the time, instead of 1 in 6. The wafer calls themselves are not changed."""
import os, sys, csv, collections, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results_store import Store

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIST = f"{ROOT}/app/demo_history.sqlite"; OUT = f"{ROOT}/app/demo_routes.csv"
FLOW = [  # step, area, tools, chambers
    ("Coat and expose", "Lithography", ["SCAN-01", "SCAN-02", "SCAN-03"], []),
    ("Poly etch", "Etch", ["ETCH-01", "ETCH-02", "ETCH-03"], ["A", "B"]),
    ("Oxide CVD", "Deposition", ["CVD-01", "CVD-02", "CVD-03"], ["A", "B"]),
    ("Oxide CMP", "CMP", ["CMP-01", "CMP-02"], ["A", "B"]),
    ("Post-CMP clean", "Wet clean", ["WET-01", "WET-02", "WET-03"], []),
    ("Source/drain implant", "Implant", ["IMP-01", "IMP-02"], []),
    ("Anneal", "Thermal", ["RTP-01", "RTP-02"], []),
]
PLANT = {"type": "Edge-Loc", "min_wafers": 3, "step": "Poly etch", "tool": "ETCH-02", "chamber": "B", "share": 0.85}


def main():
    rng = random.Random(20261219)
    lots = collections.OrderedDict()
    for r in Store(HIST).rows(): lots.setdefault(r["lot"], []).append(r)
    out = []; planted = 0
    for lot, ws in lots.items():
        heavy = sum(PLANT["type"] in (w["defect_types"] or "") for w in ws) >= PLANT["min_wafers"]
        for step, area, tools, chs in FLOW:
            tool = rng.choice(tools); ch = rng.choice(chs) if chs else ""
            if step == PLANT["step"] and heavy and rng.random() < PLANT["share"]:
                tool, ch = PLANT["tool"], PLANT["chamber"]; planted += 1
            out.append({"lot": lot, "step": step, "area": area, "tool": tool, "chamber": ch})
        out.append({"lot": lot, "step": "Probe test", "area": "Test", "tool": ws[0]["tester"], "chamber": ""})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, ["lot", "step", "area", "tool", "chamber"]); w.writeheader(); w.writerows(out)
    print(len(lots), "lots,", len(out), "route rows,", planted, "lots planted on", PLANT["tool"], PLANT["chamber"])


if __name__ == "__main__":
    main()
