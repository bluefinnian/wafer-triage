"""Per-product settings: which bins pass, what each bin means, how sensitive the defect call is, and the alert rule.

A JSON file named by WT_PRODUCT_CONFIG (optional). Every key is optional; "default" applies to every product and a
product's own entry overrides it key by key. Example (also in docs/product_config.example.json):

{
  "default": {"good_bins": [1], "sensitivity": "default",
              "bin_names": {"1": "Pass", "5": "Leakage", "7": "Continuity"}},
  "products": {
    "AUTO-MCU-28": {"sensitivity": "strict", "alerts": {"ratio": 1.5}},
    "CONSUMER-PMIC": {"good_bins": [1, 2], "sensitivity": "relaxed", "bin_names": {"2": "Pass (grade B)"}}
  }
}

good_bins    hard bins (STDF), bin codes (E142) or CSV bins counted as passing. Applied after the file is read, so
             the same file can be scored against each product's own bin list.
sensitivity  strict | default | relaxed | lenient, or a number (the checker threshold). Levels are set on WM-811K
             validation lots for a target defect-miss rate of 0.5%, 1%, 2% and 5% (models/final/sensitivity.json,
             src/sensitivity.py). Lower misses cost more false alarms.
bin_names    names shown next to bin numbers in results and in the reviewer workspace.
alerts       overrides for the trend alert rule (see trends.CFG), used for this product's alerts.
"""
import json, os
import numpy as np

KEYS = {"good_bins", "sensitivity", "bin_names", "alerts"}
LEVELS = ("strict", "default", "relaxed", "lenient")


class ProductConfig:
    def __init__(self, path=None, model_dir=None):
        path = path if path is not None else os.environ.get("WT_PRODUCT_CONFIG")
        self.raw = json.load(open(path)) if path else {}
        self.default = dict(self.raw.get("default", {})); self.products = {str(k): dict(v) for k, v in self.raw.get("products", {}).items()}
        for name, d in [("default", self.default)] + list(self.products.items()):
            bad = set(d) - KEYS
            if bad: raise ValueError("product config %s: unknown keys %s" % (name, sorted(bad)))
            s = d.get("sensitivity")
            if s is not None and not isinstance(s, (int, float)) and s not in LEVELS:
                raise ValueError("product config %s: sensitivity must be one of %s or a number" % (name, ", ".join(LEVELS)))
        self.levels = {}
        if model_dir and os.path.exists(os.path.join(model_dir, "sensitivity.json")):
            self.levels = {k: v["checker_threshold"] for k, v in json.load(open(os.path.join(model_dir, "sensitivity.json")))["levels"].items()}

    def get(self, product):
        out = dict(self.default); p = self.products.get(str(product or ""), {})
        for k, v in p.items():
            out[k] = dict(out.get(k, {}), **v) if k in ("bin_names", "alerts") else v
        return out

    def checker_threshold(self, product):
        """None means: use the model's own threshold."""
        s = self.get(product).get("sensitivity")
        if s is None or s == "default": return None
        if isinstance(s, (int, float)): return float(s)
        if s not in self.levels: raise ValueError("sensitivity level %r needs models/final/sensitivity.json" % s)
        return float(self.levels[s])

    def good_bins(self, product):
        g = self.get(product).get("good_bins"); return {int(b) for b in g} if g else None

    def bin_name(self, product, b):
        return self.get(product).get("bin_names", {}).get(str(b), "")

    def alert_cfg(self, product, base):
        return dict(base, **self.get(product).get("alerts", {}))


def apply_good_bins(w, good):
    """Re-decide pass/fail from the bins a file carries (not for pass/fail-only inputs)."""
    if not good or w.meta.get("bin_kind") not in ("hard_bin", "bin_code", "bin"): return w
    die = w.map > 0
    w.map = np.where(die, np.where(np.isin(w.bins, sorted(good)), 1, 2), 0).astype(w.map.dtype); return w
