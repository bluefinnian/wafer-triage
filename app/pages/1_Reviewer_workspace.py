"""Reviewer workspace: go through flagged wafers one at a time, see why each was flagged and the most similar
confirmed wafers, accept or correct the call with the keyboard, look at whole lots, and keep every correction
(reviews/corrections.csv plus the map itself) as labelled data for retraining.
Input: tester files (STDF, SEMI E142 XML, CSV), or .npz with one 2-D map per array (values 0/1/2, arrays named
LOT__WAFER). Files with bin codes also get a bin view: which bins the flagged pattern is made of."""
import os, sys, io, csv, json, hashlib, datetime, tempfile
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
try:
    import torch  # noqa: F401  (full install)
    from wt_infer import Triage
    from wt_data import CLASSES
    from wt_shape import features, explain
except ImportError:  # in-browser demo: NumPy twins, checked by src/check_numpy_twin.py
    from wt_infer_np import Triage, CLASSES
    from wt_shape_np import features, explain
IN_BROWSER = sys.platform == "emscripten"
from fab_io import read_any
from product_config import ProductConfig, apply_good_bins
from bin_pattern import pattern_bins, pattern_mask

st.set_page_config(page_title="Reviewer workspace", layout="wide")
TYPES = CLASSES[1:]; CHOICES = TYPES + ["none", "New pattern"]
REV = os.path.join(ROOT, "reviews"); LOG = os.path.join(REV, "corrections.csv")
FIELDS = ["time_utc", "reviewer", "batch", "wafer", "lot", "map_sha1", "model_call", "model_types", "reviewer_types", "agreed", "note"]
COL = np.array([[242, 242, 242], [127, 167, 217], [192, 57, 43]], np.uint8)
BIN_COL = np.array([[192, 57, 43], [230, 126, 34], [142, 68, 173], [22, 160, 133], [241, 196, 15], [52, 73, 94]], np.uint8)  # top bins, then "other"


@st.cache_resource
def load():
    return Triage(os.path.join(ROOT, "models", "final"), no_review=True)


def picture(m, px=360, frame=None):
    m = np.asarray(m); s = max(1, px // max(m.shape)); img = np.repeat(np.repeat(COL[np.clip(m, 0, 2)], s, 0), s, 1)
    if frame is not None:   # coloured frame marks a flagged wafer in the lot view
        b = max(3, px // 40); img = np.pad(img, ((b, b), (b, b), (0, 0)), constant_values=0); img[:b], img[-b:], img[:, :b], img[:, -b:] = frame, frame, frame, frame
    return img


def bin_picture(m, b, px=360):
    """Failing dies coloured by bin (the pattern's bins first, up to 5 bins, then dark grey for the rest); passing dies pale."""
    m = np.asarray(m); f = m == 2; pm = pattern_mask(m) & f; top = []
    for sel in (pm, f):   # the pattern's own bins first, so its main bin gets the strongest colour
        u, c = np.unique(b[sel], return_counts=True); top += [int(x) for x in u[np.argsort(-c, kind="stable")] if int(x) not in top]
    top = top[:5]
    img = COL[np.clip(m, 0, 2)].copy(); img[m == 1] = [214, 226, 240]
    for i, v in enumerate(top): img[f & (b == v)] = BIN_COL[i]
    img[f & ~np.isin(b, top)] = BIN_COL[5]
    s_ = max(1, px // max(m.shape)); return np.repeat(np.repeat(img, s_, 0), s_, 1), top


def hexc(c): return "#%02x%02x%02x" % tuple(int(v) for v in c)


def load_files(files, pc):
    """Tester files -> names, maps, bins (None when the file has pass/fail only), products."""
    names, maps, bins, prods = [], [], [], []
    for name, data in files:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, os.path.basename(name)); open(p, "wb").write(data)
            for w in read_any(p):
                apply_good_bins(w, pc.good_bins(w.meta.get("product")))
                names.append("%s__%s" % (w.meta.get("lot") or os.path.splitext(os.path.basename(name))[0], w.meta.get("wafer") or len(names) + 1))
                maps.append(w.map); prods.append(w.meta.get("product", ""))
                bins.append(None if w.meta.get("bin_kind") == "pass_fail" else w.bins)
    return names, maps, bins, prods


def lot_of(name): return name.split("__")[0] if "__" in name else "(no lot)"


def button(label, key, shortcut, **kw):
    try: return st.button(label, key=key, shortcut=shortcut, **kw)
    except TypeError: return st.button(label, key=key, **kw)   # older Streamlit: no keyboard shortcuts


def log_review(r, reviewer_types, note):
    os.makedirs(os.path.join(REV, "maps"), exist_ok=True)
    m = np.ascontiguousarray(ss.maps[r["index"]]).astype(np.uint8); h = hashlib.sha1(m.tobytes() + str(m.shape).encode()).hexdigest()
    np.save(os.path.join(REV, "maps", h + ".npy"), m)
    model_types = r.get("defect_types", r["predicted"])
    rec = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "reviewer": ss.get("reviewer", "") or "anonymous",
           "batch": ss.batch_name, "wafer": r["name"], "lot": lot_of(r["name"]), "map_sha1": h, "model_call": r["predicted"],
           "model_types": model_types, "reviewer_types": " + ".join(reviewer_types),
           "agreed": sorted(model_types.split(" + ")) == sorted(reviewer_types), "note": note}
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(rec)
    ss.done[r["name"]] = rec["reviewer_types"]


tri = load(); ss = st.session_state
ss.setdefault("done", {}); ss.setdefault("pos", 0)
st.title("Reviewer workspace")
with st.sidebar:
    ss.reviewer = st.text_input("Your name (saved with each review)", ss.get("reviewer", ""))
    scope = st.radio("Queue", ["Flagged wafers only", "All wafers"], help="Flagged: called defective, unverified, unknown product or row stripes.")
    st.caption("Keys: A accept, S save correction, J next, K back.")

PC_PATH = os.environ.get("WT_PRODUCT_CONFIG"); DEMO_PC = os.path.join(ROOT, "app", "demo_product_config.json")
ups = st.file_uploader("Wafer files: STDF, SEMI E142 XML, CSV, or .npz maps (name arrays LOT__WAFER for the lot view)",
                       type=["stdf", "std", "xml", "csv", "npz"], accept_multiple_files=True)
key = tuple(sorted(u.name for u in ups)) if ups else None
if ups and ss.get("batch_key") != key:
    try:
        ss.pc = ProductConfig(PC_PATH or "", os.path.join(ROOT, "models", "final"))
        ss.names, ss.maps, ss.bins, ss.prods = load_files([(u.name, u.getvalue()) for u in ups], ss.pc)
    except ValueError as e: st.error("Could not read the files: %s" % e); st.stop()
    ss.batch_key = key; ss.batch_name = ", ".join(key)[:120]; ss.pop("rows", None)
elif not ups and "maps" not in ss:
    d1, d2 = st.columns(2)
    if d1.button("Load the demo batch (3 WM-811K test lots)"):
        z = np.load(os.path.join(ROOT, "app", "demo_review.npz"), allow_pickle=False); ss.pc = ProductConfig("", None)
        ss.batch_name = "demo_review.npz"; ss.names = list(z.files); ss.maps = [z[k] for k in ss.names]; ss.bins = [None] * len(ss.maps)
        ss.prods = [""] * len(ss.maps); ss.pop("rows", None); st.rerun()
    if d2.button("Load the demo lots with bin codes (STDF, bins simulated)"):
        dd = os.path.join(ROOT, "app", "demo_bins"); ss.pc = ProductConfig(DEMO_PC, os.path.join(ROOT, "models", "final"))
        ss.names, ss.maps, ss.bins, ss.prods = load_files([(f, open(os.path.join(dd, f), "rb").read()) for f in sorted(os.listdir(dd))], ss.pc)
        ss.batch_name = "demo_bins (STDF)"; ss.pop("rows", None); st.rerun()
    st.info("Upload files or load a demo batch."); st.stop()

bad = [n for n, m in zip(ss.names, ss.maps) if m.ndim != 2 or not np.isin(np.unique(m), [0, 1, 2]).all()]
if bad: st.error("Not 2-D maps with values 0/1/2: %s" % ", ".join(bad[:10])); st.stop()
if "rows" not in ss:
    with st.spinner("Scoring %d wafers" % len(ss.maps)):
        rows, _ = tri.triage(ss.maps)
        for r in rows: r["name"] = ss.names[r["index"]]
        ss.rows = sorted(rows, key=lambda r: r["index"]); ss.pos = 0

def flagged(r): return r["predicted"] not in ("none", "clean") or r["reason"] != "model"
queue = [r for r in ss.rows if scope == "All wafers" or flagged(r)]
todo = [r for r in queue if r["name"] not in ss.done]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Wafers in batch", len(ss.rows)); c2.metric("In queue", len(queue)); c3.metric("Reviewed", len([r for r in queue if r["name"] in ss.done])); c4.metric("Left", len(todo))

if IN_BROWSER:
    st.caption("This demo runs in your browser: saved reviews last only while this tab is open. Use **Download corrections (CSV)** "
               "on the Corrections log tab to keep them.")
tab_q, tab_lot, tab_log = st.tabs(["Review queue", "Lot view", "Corrections log"])
with tab_q:
    if not queue: st.success("Nothing flagged in this batch."); st.stop()
    ss.pos = min(ss.pos, len(queue) - 1); r = queue[ss.pos]; m = ss.maps[r["index"]]
    left, mid, right = st.columns([1.15, 1.45, 1.3])
    with left:
        st.subheader(r["name"].replace("__", " / "))
        st.caption("Wafer %d of %d in the queue" % (ss.pos + 1, len(queue)))
        b = ss.bins[r["index"]] if ss.get("bins") else None
        view = st.radio("Colour", ["Pass / fail", "Bins"], horizontal=True, key="view", label_visibility="collapsed") if b is not None else "Pass / fail"
        if view == "Bins":
            img, top = bin_picture(m, b); st.image(img)
            prod = ss.prods[r["index"]]
            st.markdown(" ".join("<span style='color:%s'>■</span> %s" % (hexc(BIN_COL[i]), ("bin %d %s" % (v, ss.pc.bin_name(prod, v))).strip())
                                 for i, v in enumerate(top)) + (" <span style='color:%s'>■</span> other" % hexc(BIN_COL[5])), unsafe_allow_html=True)
        else:
            st.image(picture(m), caption="%dx%d dies. Red: failing, blue: passing" % m.shape)
    with mid:
        call = r.get("defect_types", r["predicted"])
        st.markdown("**Model call:** %s" % call)
        if r["reason"] != "model": st.warning(r["reason"])
        st.markdown("**Why:**\n" + "\n".join("- " + s for s in explain(features(m))))
        if b is not None and (m == 2).any():
            prod = ss.prods[r["index"]]; pb = pattern_bins(m, b, lambda v: ss.pc.bin_name(prod, v))
            st.markdown("**Bins:** " + pb["sentence"])
            st.dataframe([{"Bin": ("%d %s" % (x["bin"], x["name"])).strip(), "In pattern": "%d (%.0f%%)" % (x["in_pattern"], 100 * x["share_of_pattern"]),
                           "Scattered": "-" if x["share_of_scattered"] is None else "%d (%.0f%%)" % (x["scattered"], 100 * x["share_of_scattered"])}
                          for x in pb["rows"]], hide_index=True, width="stretch")
        Q, _ = tri.defect_types([m])
        if Q is not None:
            st.markdown("**Type scores** (multi-label model)")
            for j in np.argsort(-Q[0])[:4]: st.progress(float(Q[0, j]), text="%s %.0f%%" % (TYPES[j], 100 * Q[0, j]))
        if r["name"] in ss.done: st.info("Already reviewed: %s" % ss.done[r["name"]])
        default = [t for t in call.split(" + ") if t in CHOICES] or ["none"]
        try: pick = st.pills("Correct types", CHOICES, selection_mode="multi", default=default, key="pick_%s" % r["name"], wrap=True)
        except TypeError: pick = st.pills("Correct types", CHOICES, selection_mode="multi", default=default, key="pick_%s" % r["name"])
        note = st.text_input("Note (optional)", key="note_%s" % r["name"])
        b1, b2 = st.columns(2)
        with b1: acc = button("Accept", "acc", "a", type="primary", width="stretch")
        with b2: save = button("Save correction", "save", "s", width="stretch")
        b3, b4 = st.columns(2)
        with b3: back = button("Back", "back", "k", width="stretch")
        with b4: nxt = button("Next", "next", "j", width="stretch")
        if acc: log_review(r, default, note); ss.pos = min(ss.pos + 1, len(queue) - 1); st.rerun()
        if save:
            if not pick: st.error("Pick at least one type, or none.")
            else: log_review(r, sorted(pick), note); ss.pos = min(ss.pos + 1, len(queue) - 1); st.rerun()
        if back: ss.pos = max(ss.pos - 1, 0); st.rerun()
        if nxt: ss.pos = min(ss.pos + 1, len(queue) - 1); st.rerun()
    with right:
        st.markdown("**Most similar confirmed wafers**")
        sims = tri.similar(m)
        cols = st.columns(3)
        for i, s in enumerate(sims):
            cols[i % 3].image(picture(s["map"], 150), caption="%s · %s" % (" + ".join(s["labels"]), "WM" if s["source"] == "WM-811K" else "Mixed"))

with tab_lot:
    lots = sorted({lot_of(n) for n in ss.names})
    lot = st.selectbox("Lot", lots)
    lr = [r for r in ss.rows if lot_of(r["name"]) == lot]
    counts = {}
    for r in lr:
        for t in r.get("defect_types", r["predicted"]).split(" + "): counts[t] = counts.get(t, 0) + 1
    st.caption("Red frame: flagged for review.")
    st.markdown("**%d wafers.** Calls: %s" % (len(lr), ", ".join("%s %d" % kv for kv in sorted(counts.items(), key=lambda kv: -kv[1]))))
    cols = st.columns(8)
    for i, r in enumerate(lr):
        tag = r.get("defect_types", r["predicted"]) + (" (reviewed)" if r["name"] in ss.done else "")
        fr = (192, 57, 43) if flagged(r) else None
        cols[i % 8].image(picture(ss.maps[r["index"]], 140, fr), caption="%s: %s" % (r["name"].split("__")[-1], tag))

with tab_log:
    if os.path.exists(LOG):
        rec = list(csv.DictReader(open(LOG)))
        agreed = sum(x["agreed"] == "True" for x in rec)
        st.markdown("**%d reviews saved, model agreed on %d (%.0f%%).** Each map is kept in reviews/maps/ so corrections can be used to retrain." % (len(rec), agreed, 100 * agreed / max(len(rec), 1)))
        st.dataframe(rec[::-1], hide_index=True, width="stretch")
        st.download_button("Download corrections (CSV)", open(LOG, "rb").read(), "corrections.csv", "text/csv")
    else:
        st.info("No reviews saved yet.")
