"""WM-811K triage app. Upload a batch of wafer maps; get them back ordered by needs-a-human.

Input: a .npz file where every array is one wafer map (2-D, values 0 = off-wafer, 1 = good die,
2 = failing die; any size). Loaded with allow_pickle=False. A demo batch from the held-out test lots
is available without upload.
Run:  streamlit run app/streamlit_app.py
"""
import os, sys, io
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
try:
    import torch  # noqa: F401  (full install: PyTorch model)
    from wt_infer import Triage
except ImportError:  # in-browser demo: NumPy twin of the same model, checked by src/check_numpy_twin.py
    from wt_infer_np import Triage

st.set_page_config(page_title="Wafer map triage", layout="wide")
CMAP = ListedColormap(["#f2f2f2", "#7fa7d9", "#c0392b"])


@st.cache_resource
def load(no_review):
    return Triage(os.path.join(ROOT, "models", "final"), no_review=no_review)


st.title("Wafer map triage")
no_review = st.toggle("No reviewers (every map gets an automatic label)", value=True)
tri = load(no_review)
nr = tri.calib["no_review"]
if getattr(tri, "ml", None) is not None:
    mlc = tri.calib["multilabel"]
    st.caption("The defect_types column lists every defect type found on a wafer, so overlapping signatures such as Scratch + Edge-Loc are named together "
               "(multi-label model trained on WM-811K and MixedWM38: on held-out MixedWM38 maps, %.1f%% of wafers get exactly the right set of types)."
               % (100 * mlc["mixedwm38_test_exact_match"])
               + (" A second type model, also trained on synthetic wafers, is averaged in (each map scored in four quarter turns) so mixed defects drawn in other styles are named too "
                  "(held-out synthetic mixed wafers named exactly: %.0f%%, up from %.0f%%)."
                  % (100 * mlc["synthetic_test_mixed_exact_match"], 100 * mlc["single_model_synthetic_test_mixed_exact_match"])
                  if "ensemble" in mlc else ""))
if no_review:
    if getattr(tri, "checker", None) is not None:
        ck = nr["checker"]
        st.caption("No-reviewer mode: an automatic second check (the CNN's scores plus the map's full-resolution shape: lines, clusters, edge position) "
                   "decides defect or none, set for a 1%% miss rate. "
                   "On held-out test lots: %.1f%% of real defects called \"none\", %.1f%% of good wafers called a defect. "
                   "%s"
                   % (100 * ck["test_miss_rate"], 100 * ck["test_false_alarm_rate_on_good"],
                      ("On held-out MixedWM38 test maps (its train split was used to fit the check): %.1f%% of defects missed, %.1f%% of normal wafers flagged."
                       % (100 * ck["mixedwm38_test_any_defect_miss_rate"], 100 * ck["mixedwm38_test_normal_false_alarm_rate"])
                       if "mixedwm38_test_any_defect_miss_rate" in ck else
                       "On outside data (MixedWM38): %.1f%% of defects missed, %.1f%% of good wafers flagged."
                       % (100 * ck["mixedwm38_miss_rate"], 100 * ck["mixedwm38_false_alarm_rate"]) if "mixedwm38_miss_rate" in ck else "")))
    else:
        st.caption("No-reviewer mode (CNN score only, no second check): a map is called a defect when P(any defect) is at least %.3f. "
                   "On held-out test lots: %.1f%% of real defects called \"none\", %.0f%% of good wafers called a defect."
                   % (nr["defect_threshold"], 100 * nr["test_miss_rate"], 100 * nr["test_false_alarm_rate_on_good"]))
    st.caption("Maps unlike any labelled map are marked \"unverified\"; never-labelled products are marked \"Unknown product\".")
else:
  st.caption("Human-routed maps come first, ordered by needs-a-human = 1 − calibrated confidence. A map goes to a human if its "
           "confidence is below %.1f%%, if it is unlike every labelled map, or if its product (grid size) was never labelled. "
           "On held-out test lots, auto-routed maps were %.1f%% correct." % (100 * tri.auto_threshold, 100 * tri.calib["auto_accept_accuracy_test"]))

up = st.file_uploader("Batch of wafer maps (.npz, one 2-D array per map)", type=["npz"])
if up is not None:
    z = np.load(io.BytesIO(up.getvalue()), allow_pickle=False)
    names = list(z.files); maps = [z[k] for k in names]
elif st.button("Use the demo batch (200 maps from held-out test lots)"):
    z = np.load(os.path.join(ROOT, "app", "demo_batch.npz"), allow_pickle=False)
    names = list(z.files); maps = [z[k] for k in names]
else:
    st.info("Upload a batch or use the demo batch."); st.stop()

bad = [n for n, m in zip(names, maps) if m.ndim != 2 or not np.isin(np.unique(m), [0, 1, 2]).all()]
if bad:
    st.error("These arrays are not 2-D maps with values 0/1/2: %s" % ", ".join(bad[:10])); st.stop()

rows, m32 = tri.triage(maps)
for r in rows: r["name"] = names[r["index"]]
n_h = sum(r["route"] == "human" for r in rows)
c1, c2, c3 = st.columns(3)
if no_review:
    n_d = sum(r["predicted"] not in ("none", "clean") for r in rows)
    c1.metric("Maps", len(rows)); c2.metric("Called a defect", n_d); c3.metric("Unverified or unknown", sum(r["reason"] != "model" and r["predicted"] not in ("clean",) for r in rows))
else:
    c1.metric("Maps", len(rows)); c2.metric("Need a human", n_h); c3.metric("Auto-routed", len(rows) - n_h)
st.dataframe([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "index"} for r in rows],
             width="stretch", hide_index=True)

k = st.slider("Show the top N maps (most likely defective first)" if no_review else "Show the top N maps needing a human", 4, 48, 16, 4)
cols = st.columns(8)
for j, r in enumerate(rows[:k]):
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.imshow(maps[r["index"]], cmap=CMAP, vmin=0, vmax=2, interpolation="nearest"); ax.axis("off")
    cols[j % 8].pyplot(fig); plt.close(fig)
    cols[j % 8].caption("%s: %s %.0f%%" % (r["name"], r["predicted"], 100 * r["confidence"]))

with st.expander("Calibration on held-out test lots"):
    st.image(os.path.join(ROOT, "reports", "calibration.png"))
