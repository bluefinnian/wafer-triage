"""Etch sensors: is a wafer's plasma-etch run normal? A separate model from the wafer-map classifier.

Six chamber sensors are recorded while each wafer is etched. The model (gradient boosting on the
resampled traces, trained on the 1,194 wafers of the Olszewski CMU etch data) scores each run.
It runs on NumPy only (src/etch_np.py), so the page also works in the in-browser demo.
The raw etch data has no licence, so the examples here are synthetic wafers built from group averages.
"""
import os, sys

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "app")]
import ui
from table_text import read_rows
from etch_np import EtchModel, SENSOR_NAMES, SENSOR_FILES, features, read_sensor_file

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


def sensor_chart(i, s, meta, colour):
    """One sensor: this wafer's trace over the band normal wafers stay in."""
    nb = meta["normal_band"]; mu, sd = np.array(nb["mean"][i]), np.array(nb["sd"][i]); s = np.asarray(s, float)
    band = pd.DataFrame({"t": np.linspace(0, 1, nb["points"]), "lo": mu - 2 * sd, "hi": mu + 2 * sd})
    trace = pd.DataFrame({"t": np.linspace(0, 1, len(s)), "value": s})
    x = alt.X("t:Q", title=None, axis=alt.Axis(format=".0%", tickCount=3, grid=False))
    axis = alt.Axis(tickCount=4, domain=False, ticks=False)
    return (alt.Chart(band).mark_area(color=ui.PASS_HEX, opacity=0.45).encode(x=x, y=alt.Y("lo:Q", title=None, axis=axis), y2="hi:Q")
            + alt.Chart(trace).mark_line(color=colour, strokeWidth=2).encode(
                x=x, y="value:Q", tooltip=[alt.Tooltip("t", title="Share of etch time", format=".0%"), alt.Tooltip("value", title=LABELS[SENSOR_NAMES[i]], format=".1f")])
            ).properties(height=170)


def parse_upload(files):
    """Either one CSV with the six sensor columns, or six raw files ending .6 .7 .8 .11 .12 .15."""
    if any(f.name.lower().endswith(".csv") for f in files):
        if len(files) > 1: raise ValueError("One wafer at a time: with a CSV, remove the other files from the list above")
        cols, rows = read_rows(files[0].getvalue())
        missing = [c for c in SENSOR_NAMES if c not in cols]
        if missing:
            raise ValueError("CSV is missing columns: " + ", ".join(missing))
        out = []
        for c in SENSOR_NAMES:
            v = [(ln, r[c]) for ln, r in rows if r[c].lower() not in ("", "nan")]
            for ln, t in v:
                try: ok = np.isfinite(float(t))
                except ValueError: ok = False
                if not ok: raise ValueError("Line %d: %s is '%s', not a number" % (ln, c, t))
            out.append(np.array([float(t) for _, t in v], np.float32))
        short = [c for c, v in zip(SENSOR_NAMES, out) if len(v) < 2]
        if short: raise ValueError("Each sensor needs at least 2 samples; too few for: " + ", ".join(short))
        return out
    by_suffix = {f.name.rsplit(".", 1)[-1]: f for f in files if "." in f.name}
    missing = [s for s in SENSOR_FILES if s not in by_suffix]
    if missing:
        raise ValueError("Missing sensor files ending ." + ", .".join(missing))
    out = []
    for s in SENSOR_FILES:
        try: v = read_sensor_file(by_suffix[s].getvalue().decode("utf-8", "replace"))
        except ValueError: v = np.array([])
        if len(v) < 2 or not np.isfinite(v).all(): raise ValueError("%s is not a sensor file: it needs one number per line, at least 2 lines" % by_suffix[s].name)
        out.append(v)
    return out


m = load_model(); meta = m.meta; demo = load_demo()
fold = meta["out_of_fold_fold_thresholds"]; g = meta["grouped_by_run"]

ui.page("Was this wafer's etch run normal?", "While a wafer is plasma-etched, the chamber records six sensors. This model scores the whole run "
        "and flags it when it looks abnormal. It is separate from the wafer-map classifier.", tab="Etch sensors")

src = st.radio("Wafer to score", ["Synthetic examples", "Upload my own sensor files"], horizontal=True)
series, title = None, ""
if src == "Synthetic examples":
    names = {d["name"]: d for d in meta["demo"]}
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    pick = c1.selectbox("Example", list(names), format_func=lambda n: f"{n} (group: {names[n]['group']})")
    d = names[pick]; series = list(demo[d["key"]]); title = f"{pick} (group: {d['group']})"
    csv = pd.DataFrame({c: s for c, s in zip(SENSOR_NAMES, series)}).to_csv(index=False)
    c2.download_button("Download as CSV (the upload format)", csv, file_name=pick + ".csv", mime="text/csv", icon=":material/download:")
    st.caption("The raw etch data has no licence, so no real wafer is shown. Each example is synthetic: drawn from the average "
               "trace of a group of real wafers (normal, or one kind of fault) with some noise added.")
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
    c1, c2 = st.columns([1, 3], gap="large")
    with c1:
        (st.error if flag else st.success)("**Abnormal**: send to engineering" if flag else "**Normal**",
                                           icon=":material/warning:" if flag else ":material/check_circle:")
        ui.tiles(("Abnormal score (flagged from %.3f)" % m.threshold, f"{p:.3f}"))
        dist = band_distance(series, meta); order = np.argsort(dist)[::-1]
        st.caption("Furthest from normal wafers, in normal standard deviations")
        st.dataframe(pd.DataFrame({"Sensor": [LABELS[SENSOR_NAMES[i]] for i in order],
                                   "Gap": [round(dist[i], 1) for i in order]}), hide_index=True)
    with c2:
        colour = ui.FAIL_HEX if flag else ui.DATA_HEX
        ui.key((colour, title, "line"), (ui.PASS_HEX + "77", "normal wafers (mean ± 2 sd)"))
        for start in (0, 3):
            for i, col in zip(range(start, start + 3), st.columns(3)):
                col.markdown("**%s**" % LABELS[SENSOR_NAMES[i]]); col.altair_chart(sensor_chart(i, series[i], meta, colour), width="stretch")
        st.caption("Across: share of the etch time. The gap column is a plain guide to where the trace looks odd; the decision comes from "
                   "the model score, which also uses the run length and trace summaries.")

with st.expander("How the model was tested"):
    st.markdown("Trained on the 1,194 wafers (127 abnormal, 104 production runs) of the Olszewski CMU etch data, 2001. Tested with "
                "whole runs held out: ROC AUC %.3f; at thresholds chosen on training runs only, it caught %s abnormal wafers "
                "and flagged %s normal ones. Most abnormal wafers there are deliberately odd test wafers (oxide dummies, nitride, "
                "no resist), which are easy; true process faults such as a missed etch endpoint are rare in the data (13 wafers)."
                % (g["roc_auc"]["value"], fold["abnormal_caught"], fold["normal_flagged"]))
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

with st.expander("Why there is no SECOM page"):
    st.write("SECOM (UCI, 1,567 production units with 590 sensors and a pass/fail test) was also tried. Tested the way it would "
             "be used, trained on earlier units and scored on later ones, the best model reaches ROC AUC 0.58, barely above "
             "chance; the familiar 0.74 comes from shuffling units across time. The write-up is in "
             "`reports/process/secom/WHY_SECOM_FAILS.md` in the repository.")
