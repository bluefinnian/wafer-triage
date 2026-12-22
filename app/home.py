"""WM-811K triage app. Upload a batch of wafer maps; get them back ordered by needs-a-human.

Input: a .npz file where every array is one wafer map (2-D, values 0 = off-wafer, 1 = good die,
2 = failing die; any size). Loaded with allow_pickle=False. A demo batch from the held-out test lots
is available without upload. Opened from the menu in streamlit_app.py.
"""
import os, sys, io, time
import numpy as np
import streamlit as st
import pandas as pd
import altair as alt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "app")]
import ui
try:
    import torch  # noqa: F401  (full install: PyTorch model)
    from wt_infer import Triage
except ImportError:  # in-browser demo: NumPy twin of the same model, checked by src/check_numpy_twin.py
    from wt_infer_np import Triage

DEMO = os.path.join(ROOT, "app", "demo_batch.npz")
# one labelled wafer of each type from the demo batch, shown before anything is scored
EXAMPLES = [("wafer_043", "Center"), ("wafer_185", "Donut"), ("wafer_030", "Edge-Loc"), ("wafer_024", "Edge-Ring"),
            ("wafer_014", "Loc"), ("wafer_112", "Near-full"), ("wafer_130", "Random"), ("wafer_153", "Scratch")]


@st.cache_resource
def load(no_review):
    return Triage(os.path.join(ROOT, "models", "final"), no_review=no_review)


@st.cache_data
def load_demo():
    z = np.load(DEMO, allow_pickle=False); return {k: z[k] for k in z.files}


def how_it_was_tested(tri, no_review):
    nr = tri.calib["no_review"]
    if getattr(tri, "ml", None) is not None:
        mlc = tri.calib["multilabel"]
        st.markdown("**Naming the types.** Every defect type found on a wafer is listed, so overlapping signatures such as Scratch + Edge-Loc are named together "
                    "(multi-label model trained on WM-811K and MixedWM38: on held-out MixedWM38 maps, %.1f%% of wafers get exactly the right set of types)."
                    % (100 * mlc["mixedwm38_test_exact_match"])
                    + (" A second type model, also trained on synthetic wafers, is averaged in (each map scored in four quarter turns) so mixed defects drawn in other styles are named too "
                       "(held-out synthetic mixed wafers named exactly: %.0f%%, up from %.0f%%)."
                       % (100 * mlc["synthetic_test_mixed_exact_match"], 100 * mlc["single_model_synthetic_test_mixed_exact_match"])
                       if "ensemble" in mlc else ""))
    if no_review:
        if getattr(tri, "checker", None) is not None:
            ck = nr["checker"]
            st.markdown("**Defect or none.** With no reviewers, an automatic second check (the CNN's scores plus the map's full-resolution shape: lines, clusters, edge position) "
                        "decides, set for a 1%% miss rate. "
                        "On held-out test lots: %.1f%% of real defects called \"none\", %.1f%% of good wafers called a defect. "
                        "%s"
                        % (100 * ck["test_miss_rate"], 100 * ck["test_false_alarm_rate_on_good"],
                           ("On held-out MixedWM38 test maps (its train split was used to fit the check): %.1f%% of defects missed, %.1f%% of normal wafers flagged."
                            % (100 * ck["mixedwm38_test_any_defect_miss_rate"], 100 * ck["mixedwm38_test_normal_false_alarm_rate"])
                            if "mixedwm38_test_any_defect_miss_rate" in ck else
                            "On outside data (MixedWM38): %.1f%% of defects missed, %.1f%% of good wafers flagged."
                            % (100 * ck["mixedwm38_miss_rate"], 100 * ck["mixedwm38_false_alarm_rate"]) if "mixedwm38_miss_rate" in ck else "")))
        else:
            st.markdown("**Defect or none.** CNN score only, no second check: a map is called a defect when P(any defect) is at least %.3f. "
                        "On held-out test lots: %.1f%% of real defects called \"none\", %.0f%% of good wafers called a defect."
                        % (nr["defect_threshold"], 100 * nr["test_miss_rate"], 100 * nr["test_false_alarm_rate_on_good"]))
        st.markdown("**When it is out of its depth.** Maps unlike any labelled map are marked \"unverified\"; never-labelled products are marked \"Unknown product\".")
    else:
        st.markdown("**Who sees a person.** Human-routed maps come first, ordered by needs-a-human = 1 − calibrated confidence. A map goes to a human if its "
                    "confidence is below %.1f%%, if it is unlike every labelled map, or if its product (grid size) was never labelled. "
                    "On held-out test lots, auto-routed maps were %.1f%% correct." % (100 * tri.auto_threshold, 100 * tri.calib["auto_accept_accuracy_test"]))
    st.image(os.path.join(ROOT, "reports", "calibration.png"), caption="Calibration on held-out test lots")


ui.page("Wafer map triage", "Give it a batch of wafer test maps. It says which wafers carry a defect pattern, names the pattern, "
        "and puts the ones worth looking at first.")
ss = st.session_state
c_up, c_mode = st.columns([3, 2], gap="large")
up = c_up.file_uploader("Batch of wafer maps (.npz, one 2-D array per map)", type=["npz"])
with c_mode:
    no_review = st.toggle("No reviewers (every map gets an automatic label)", value=True)
    st.caption("Every map gets a label with nobody checking." if no_review else "Maps the model is unsure about go to a person.")
tri = load(no_review)
if up is not None:
    z = np.load(io.BytesIO(up.getvalue()), allow_pickle=False)
    names = list(z.files); maps = [z[k] for k in names]; batch = up.file_id
else:
    if not ss.get("home_demo"):
        if c_up.button("Use the demo batch (200 wafers)", type="primary", help="Maps from production lots the model never saw in training."):
            ss.home_demo = True; st.rerun()
        st.subheader("The eight patterns it knows", anchor=False)
        demo = load_demo()
        ui.gallery([{"map": demo[n], "title": t} for n, t in EXAMPLES], width=100)
        ui.pass_fail_key()
        with st.expander("How well it works, and how it was tested"): how_it_was_tested(tri, no_review)
        st.stop()
    demo = load_demo(); names = list(demo); maps = list(demo.values()); batch = "demo"

bad = [n for n, m in zip(names, maps) if m.ndim != 2 or not np.isin(np.unique(m), [0, 1, 2]).all()]
if bad:
    st.error("These arrays are not 2-D maps with values 0/1/2: %s" % ", ".join(bad[:10])); st.stop()

if ss.get("home_key") != (batch, no_review):   # score once per batch, not on every click
    parts, bar = [], st.progress(0.0, text="Scoring %d wafers" % len(maps))
    for i in range(0, len(maps), ui.CHUNK):
        time.sleep(0.02)   # in the browser build this lets the page draw the progress bar
        parts.append(tri.triage(maps[i:i + ui.CHUNK])[0])
        bar.progress(min(i + ui.CHUNK, len(maps)) / len(maps), text="Scored %d of %d wafers" % (min(i + ui.CHUNK, len(maps)), len(maps)))
    bar.empty(); rows = ui.join_scored(parts, no_review)
    for r in rows: r["name"] = names[r["index"]]
    ss.home_rows = rows; ss.home_key = (batch, no_review)
rows = ss.home_rows
CLEAN = ("none", "clean")
if no_review:
    ui.tiles(("Wafers", len(rows)), ("Called a defect", sum(r["predicted"] not in CLEAN for r in rows)),
             ("Unverified or unknown", sum(r["reason"] != "model" and r["predicted"] != "clean" for r in rows)))
else:
    n_h = sum(r["route"] == "human" for r in rows)
    ui.tiles(("Wafers", len(rows)), ("Need a human", n_h), ("Auto-routed", len(rows) - n_h))

h1, h2 = st.columns([3, 2], vertical_alignment="bottom")
with h1:
    st.subheader("Most likely defective first" if no_review else "Needs a human first", anchor=False); ui.pass_fail_key()
k = h2.slider("Wafers shown", 8, 48, 16, 8)
ui.gallery([{"map": maps[r["index"]], "title": r["predicted"], "note": "%s %.0f%%" % (r["name"], 100 * r["confidence"])} for r in rows[:k]], width=100)

counts = {}
for r in rows:
    if r["predicted"] not in CLEAN:
        for t in r["predicted"].split(" + "): counts[t] = counts.get(t, 0) + 1
if counts:
    st.subheader("What was found", anchor=False)
    df = pd.DataFrame(sorted(counts.items(), key=lambda kv: -kv[1]), columns=["Pattern", "Wafers"])
    y = alt.Y("Pattern:N", sort=None, title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=8, labelLimit=160))
    x = alt.X("Wafers:Q", axis=None, scale=alt.Scale(domain=[0, float(df["Wafers"].max()) * 1.06]))
    base = alt.Chart(df).encode(x=x, y=y, tooltip=["Pattern", "Wafers"])
    st.altair_chart((base.mark_bar(color=ui.DATA_HEX, height=16, cornerRadiusEnd=4)
                     + base.mark_text(align="left", dx=6, fontSize=13, color=ui.MUTED_HEX).encode(text="Wafers:Q")).properties(height=30 * len(df)), width="stretch")
    st.caption("A wafer with two patterns counts once under each.")

st.subheader("All wafers", anchor=False)
table = pd.DataFrame([{"Wafer": r["name"], "Call": r["predicted"], "Types": r.get("defect_types", r["predicted"]), "Confidence": 100 * r["confidence"],
                       "P(any defect)": 100 * r["p_any_defect"], "Novelty": r["novelty"], "Route": r["route"], "Needs a human": 100 * r["needs_human"],
                       "Note": "" if r["reason"] == "model" else r["reason"]} for r in rows])
if (table["Types"] == table["Call"]).all(): table = table.drop(columns="Types")
if no_review: table = table.drop(columns=["Route", "Needs a human"])   # the same for every wafer in this mode
st.dataframe(table, width="stretch", hide_index=True, column_config={
    "Confidence": ui.percent_column(), "P(any defect)": ui.percent_column(), "Needs a human": ui.percent_column(),
    "Novelty": st.column_config.NumberColumn(format="%.1f", help="Distance from the nearest labelled maps. High means unlike anything in the training data."),
    "Note": st.column_config.TextColumn(width="medium")})

with st.expander("How well it works, and how it was tested"): how_it_was_tested(tri, no_review)
