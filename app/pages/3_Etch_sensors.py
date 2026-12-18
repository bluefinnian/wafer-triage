"""Etch sensors: is a wafer's plasma-etch run normal? A separate model from the wafer-map classifier.

Six chamber sensors are recorded while each wafer is etched. The model (gradient boosting on the
resampled traces, trained on the 1,194 wafers of the Olszewski CMU etch data) scores each run.
It runs on NumPy only (src/etch_np.py), so the page also works in the in-browser demo.
The raw etch data has no licence, so the examples here are synthetic wafers built from group averages.
"""
import io, os, sys

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from etch_np import EtchModel, SENSOR_NAMES, SENSOR_FILES, features, read_sensor_file

st.set_page_config(page_title="Etch sensors", layout="wide")
MD = os.path.join(ROOT, "models", "process")
LABELS = {"rf_forward": "RF forward power", "rf_reflected": "RF reflected power", "pressure": "Chamber pressure",
          "emission_405": "Emission 405 nm", "emission_520": "Emission 520 nm", "dc_bias": "DC bias"}


@st.cache_resource
def load_model():
    return EtchModel(os.path.join(MD, "etch_np.npz"), os.path.join(MD, "etch_meta.json"))


@st.cache_data
def load_demo():
    z = np.load(os.path.join(MD, "etch_demo.npz"))
    return {k: z[k] for k in z.files}


def band_distance(series, meta):
    """Per sensor: largest gap between the trace and the normal band, in normal standard deviations."""
    nb = meta["normal_band"]; mu = np.array(nb["mean"]); sd = np.array(nb["sd"]) + 1e-6
    out = []
    for i, s in enumerate(series):
        r = np.interp(np.linspace(0, len(s) - 1, nb["points"]), np.arange(len(s)), s)
        out.append(float(np.max(np.abs(r - mu[i]) / sd[i])))
    return out


def plot(series, meta, title):
    nb = meta["normal_band"]; mu = np.array(nb["mean"]); sd = np.array(nb["sd"])
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2))
    t_band = np.linspace(0, 1, nb["points"])
    for i, ax in enumerate(axes.ravel()):
        s = np.asarray(series[i]); t = np.linspace(0, 1, len(s))
        ax.fill_between(t_band, mu[i] - 2 * sd[i], mu[i] + 2 * sd[i], color="#7fa7d9", alpha=0.35, lw=0,
                        label="normal wafers (mean ± 2 sd)")
        ax.plot(t, s, color="#c0392b", lw=1.3, label="this wafer")
        ax.set_title(LABELS[SENSOR_NAMES[i]], fontsize=10); ax.tick_params(labelsize=8)
        ax.set_xlabel("share of etch time", fontsize=8)
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle(title, fontsize=11); fig.tight_layout()
    return fig


def parse_upload(files):
    """Either one CSV with the six sensor columns, or six raw files ending .6 .7 .8 .11 .12 .15."""
    if len(files) == 1 and files[0].name.lower().endswith(".csv"):
        df = pd.read_csv(files[0])
        missing = [c for c in SENSOR_NAMES if c not in df.columns]
        if missing:
            raise ValueError("CSV is missing columns: " + ", ".join(missing))
        return [df[c].dropna().to_numpy(np.float32) for c in SENSOR_NAMES]
    by_suffix = {f.name.rsplit(".", 1)[-1]: f for f in files if "." in f.name}
    missing = [s for s in SENSOR_FILES if s not in by_suffix]
    if missing:
        raise ValueError("Missing sensor files ending ." + ", .".join(missing))
    return [read_sensor_file(by_suffix[s].getvalue().decode("utf-8", "replace")) for s in SENSOR_FILES]


m = load_model(); meta = m.meta; demo = load_demo()
fold = meta["out_of_fold_fold_thresholds"]; g = meta["grouped_by_run"]

st.title("Etch sensors: was this wafer's etch run normal?")
st.caption("A separate model from the wafer-map classifier. While a wafer is plasma-etched the chamber records six sensors "
           "(RF power forward and reflected, pressure, two optical emission lines, DC bias). The model scores the whole run "
           "and flags it as abnormal when the score is at least %.3f." % m.threshold)
st.caption("Trained on the 1,194 wafers (127 abnormal, 104 production runs) of the Olszewski CMU etch data, 2001. Tested with "
           "whole runs held out: ROC AUC %.3f; at thresholds chosen on training runs only, it caught %s abnormal wafers "
           "and flagged %s normal ones. Most abnormal wafers there are deliberately odd test wafers (oxide dummies, nitride, "
           "no resist), which are easy; true process faults such as a missed etch endpoint are rare in the data (13 wafers)."
           % (g["roc_auc"]["value"], fold["abnormal_caught"], fold["normal_flagged"]))

src = st.radio("Wafer to score", ["Synthetic examples", "Upload my own sensor files"], horizontal=True)
series, title = None, ""
if src == "Synthetic examples":
    st.info("The raw etch data has no licence, so no real wafer is shown. Each example is synthetic: drawn from the average "
            "trace of a group of real wafers (normal, or one kind of fault) with some noise added.")
    names = {d["name"]: d for d in meta["demo"]}
    pick = st.selectbox("Example", list(names))
    d = names[pick]; series = list(demo[d["key"]]); title = f"{pick} (group: {d['group']})"
    csv = pd.DataFrame({c: s for c, s in zip(SENSOR_NAMES, series)}).to_csv(index=False)
    st.download_button("Download this example as CSV (the upload format)", csv, file_name=pick + ".csv", mime="text/csv")
else:
    st.write("Upload either **one CSV** with columns " + ", ".join(f"`{c}`" for c in SENSOR_NAMES) +
             " (one row per sample), or the **six raw files** of one wafer in the CMU release format, ending "
             + ", ".join(f"`.{s}`" for s in SENSOR_FILES) + ".")
    files = st.file_uploader("Sensor files", accept_multiple_files=True)
    if files:
        try:
            series = parse_upload(files); title = "Uploaded wafer"
            features(series)
        except ValueError as e:
            st.error(str(e)); series = None

if series is not None:
    p, flag = m.score_wafer(series)
    c1, c2 = st.columns([1, 3])
    c1.metric("Abnormal score", f"{p:.3f}")
    (c1.error if flag else c1.success)("**Abnormal**: send to engineering" if flag else "**Normal**")
    dist = band_distance(series, meta)
    order = np.argsort(dist)[::-1]
    c1.caption("Furthest from normal wafers (in normal standard deviations):")
    c1.dataframe(pd.DataFrame({"sensor": [LABELS[SENSOR_NAMES[i]] for i in order],
                               "gap": [round(dist[i], 1) for i in order]}), hide_index=True)
    c2.pyplot(plot(series, meta, title))
    st.caption("The gap column is a plain guide to where the trace looks odd; the decision comes from the model score, "
               "which also uses the run length and trace summaries.")

with st.expander("How the model was tested"):
    rows = [("Runs held out (honest)", "gradient boosting (shipped)", g["roc_auc"]["value"]),
            ("Runs held out (honest)", "logistic regression", g["logistic_roc_auc"]["value"]),
            ("Runs held out (honest)", "run length only (shortcut check)", g["length_only_roc_auc"]["value"]),
            ("Wafers shuffled (leaked)", "gradient boosting", meta["leaked_shuffled_roc_auc"]["value"])]
    st.table(pd.DataFrame(rows, columns=["Split", "Model", "ROC AUC"]))
    st.write("Abnormal wafers caught, by kind, at the shipped threshold (scores from models that never saw that run):")
    st.table(pd.DataFrame(list(meta["out_of_fold_at_threshold"]["by_fault"].items()), columns=["Kind", "Caught"]))
    st.caption("The shipped threshold was chosen on these same held-out scores, so this table is slightly optimistic "
               "(%s caught, %s normal flagged; with thresholds chosen on training runs only: %s and %s). "
               "Run ids alone would give the label away (most runs hold only normal or only abnormal wafers), "
               "which is why whole runs are held out." % (
                   meta["out_of_fold_at_threshold"]["abnormal_caught"], meta["out_of_fold_at_threshold"]["normal_flagged"],
                   fold["abnormal_caught"], fold["normal_flagged"]))
    st.caption("Source: Olszewski, R. T. (2001). Generalized Feature Extraction for Structural Pattern Recognition in "
               "Time-Series Data. PhD thesis, Carnegie Mellon University. The raw release states no licence, so it is not "
               "redistributed; only the fitted model and group averages are.")

st.divider()
st.subheader("Why there is no SECOM page")
st.write("SECOM (UCI, 1,567 production units with 590 sensors and a pass/fail test) was also tried. Tested the way it would "
         "be used, trained on earlier units and scored on later ones, the best model reaches ROC AUC 0.58, barely above "
         "chance; the familiar 0.74 comes from shuffling units across time. The write-up is in "
         "`reports/process/secom/WHY_SECOM_FAILS.md` in the repository.")
