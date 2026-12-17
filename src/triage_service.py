"""One entry point for every way of running the tool: command line, web API and drop folder.
score_files() reads fab files (fab_io), runs the triage model (wt_infer.Triage) and returns one result per wafer with
the file's lot, wafer, product, tester and time attached; results can be written as CSV, JSON and E142 and are
appended to the history store (results_store) that the trend alerts read.

Settings come from environment variables (all optional):
  WT_ENGINE      torch | numpy (default: torch if installed)
  WT_MODEL_DIR   model folder (default models/final)          WT_NO_REVIEW  1 = no-reviewer mode (default 1)
  WT_DB          history database (default runs/history.sqlite) WT_GOOD_BINS  e.g. "1,2" = hard bins counted as pass
  WT_PRODUCT_CONFIG  JSON with per-product settings (see product_config.py)"""
import os, sys, json, csv, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fab_io import read_any, write_e142
from results_store import Store


def _engine():
    """'torch' (full install) or 'numpy' (the NumPy twin: no PyTorch, scikit-learn or SciPy; checked equal by
    check_numpy_twin.py). WT_ENGINE picks one; by default PyTorch is used when installed."""
    want = os.environ.get("WT_ENGINE", "auto")
    if want in ("auto", "torch"):
        try:
            from wt_infer import Triage; return Triage, "torch"
        except ImportError:
            if want == "torch": raise
    from wt_infer_np import Triage; return Triage, "numpy"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["lot", "wafer", "product", "tester", "start_time", "source", "grid", "n_die", "n_fail", "predicted", "defect_types", "reason",
          "p_any_defect", "confidence", "novelty", "route", "bin_summary"]
_TRI = {}


def settings():
    gb = os.environ.get("WT_GOOD_BINS")
    return {"model_dir": os.environ.get("WT_MODEL_DIR", os.path.join(ROOT, "models", "final")),
            "no_review": os.environ.get("WT_NO_REVIEW", "1") == "1", "db": os.environ.get("WT_DB", os.path.join(ROOT, "runs", "history.sqlite")),
            "good_bins": {int(b) for b in gb.split(",")} if gb else None}


def triage_model(s=None):
    s = s or settings(); k = (s["model_dir"], s["no_review"])
    if k not in _TRI: T, _ = _engine(); _TRI[k] = T(s["model_dir"], no_review=s["no_review"])
    return _TRI[k]


def model_version(s=None):
    s = s or settings(); h = hashlib.sha256()
    for f in sorted(os.listdir(s["model_dir"])):
        if f.endswith((".pt", ".pkl", ".json")): h.update(open(os.path.join(s["model_dir"], f), "rb").read())
    return h.hexdigest()[:12]


def bin_summary(w):
    """Which bins the failing dies carry (top 5), so a reviewer can tell e.g. a continuity fail from a functional fail."""
    b = w.bins[w.map == 2]
    if b.size == 0: return {}
    u, c = np.unique(b, return_counts=True); o = np.argsort(-c)[:5]
    return {str(int(u[i])): int(c[i]) for i in o}


def score_wafers(wafers, s=None, store=True):
    s = s or settings(); tri = triage_model(s)
    if not wafers: return []
    rows, _ = tri.triage([w.map for w in wafers]); rows = sorted(rows, key=lambda r: r["index"])
    out = []
    for w, r in zip(wafers, rows):
        m = w.map; res = {k: w.meta.get(k, "") for k in ["lot", "wafer", "product", "tester", "start_time", "source"]}
        res.update(grid="%dx%d" % m.shape, n_die=int((m > 0).sum()), n_fail=int((m == 2).sum()), bin_summary=bin_summary(w))
        res.update({k: r.get(k) for k in ["predicted", "defect_types", "reason", "p_any_defect", "confidence", "novelty", "route"]})
        if res["defect_types"] is None: res["defect_types"] = res["predicted"]
        out.append(res)
    if store and s["db"]: Store(s["db"]).add(out, model_version(s))
    return out


def score_files(paths, s=None, store=True):
    s = s or settings(); wafers = []
    for p in paths:
        got = read_any(p, s["good_bins"])
        if not got: raise ValueError("no wafer maps found in %s" % os.path.basename(p))
        wafers += got
    return wafers, score_wafers(wafers, s, store)


def write_results(results, out_dir, stem, wafers=None, e142=False):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for r in results: w.writerow({k: (json.dumps(r[k]) if k == "bin_summary" else r.get(k)) for k in FIELDS})
    json.dump(results, open(os.path.join(out_dir, stem + ".json"), "w"), indent=1, default=float)
    if e142 and wafers:
        for wf, r in zip(wafers, results):
            name = "%s_%s_%s.e142.xml" % (stem, r.get("lot") or "lot", r.get("wafer") or "wafer")
            write_e142(os.path.join(out_dir, "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)), wf, r)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Score wafer maps from STDF, SEMI E142, CSV or .npz files.")
    p.add_argument("files", nargs="+"); p.add_argument("--out", default="results"); p.add_argument("--e142", action="store_true", help="also write one E142 map per wafer")
    p.add_argument("--no-store", action="store_true", help="do not add the results to the history database")
    a = p.parse_args(argv)
    wafers, res = score_files(a.files, store=not a.no_store)
    stem = os.path.splitext(os.path.basename(a.files[0]))[0] if len(a.files) == 1 else "batch"
    write_results(res, a.out, stem, wafers, a.e142)
    n_def = sum(r["predicted"] not in ("none", "clean") for r in res)
    print("%d wafers scored, %d called defective; results in %s/%s.csv" % (len(res), n_def, a.out, stem))


if __name__ == "__main__":
    main()
