"""Process causes: which process steps to check for a defect shape, and which tool or chamber the affected lots share.
Shape-to-step suggestions are rules of thumb (src/process_causes.py). Commonality needs route history from the fab's MES;
until one is uploaded, a SIMULATED route history for the demo lots is used, with one planted cause."""
import os, sys, json
import pandas as pd
import altair as alt
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import trends, process_causes, commonality
from results_store import Store

st.set_page_config(page_title="Process causes", layout="wide")
DB = os.environ.get("WT_DB", os.path.join(ROOT, "runs", "history.sqlite")); DEMO = os.path.join(ROOT, "app", "demo_history.sqlite")
DEMO_ROUTES = os.path.join(ROOT, "app", "demo_routes.csv"); EVAL = os.path.join(ROOT, "reports", "commonality_eval.json")


@st.cache_data(ttl=60)
def load(path, mtime):
    return Store(path).rows()


@st.cache_data
def load_routes(data):
    return commonality.read_routes(data)


use_demo = not (os.path.exists(DB) and os.path.getsize(DB) > 0 and Store(DB).rows())
path = DEMO if use_demo else DB
rows = load(path, os.path.getmtime(path))

st.title("Where in the fab to look")
st.write("Two steps. A defect shape narrows the search to a few process areas. The lots' route history (which tool and "
         "chamber each lot ran on) then shows which machine the affected wafers have in common.")

# ---------------------------------------------------------------- 1. shape -> process areas
st.header("1. What each shape usually points to")
st.caption(process_causes.NOTE)
counts = {t: sum(t in trends._types(r) for r in rows) for t in trends.TYPES}
t1 = st.selectbox("Defect shape", trends.TYPES, index=trends.TYPES.index("Edge-Loc"),
                  format_func=lambda t: f"{t} ({counts[t]:,} wafers in this history)", key="shape")
st.dataframe(pd.DataFrame([{"Check first": s["area"], "Why this shape can come from there": s["why"], "What to look at": s["check"]}
                           for s in process_causes.suggest(t1)]), hide_index=True, width="stretch")
st.caption("Sources: [Averroes, wafer defect map analysis](https://averroes.ai/blog/wafer-defect-map-analysis); "
           "[Semiconductor Engineering, defects at the wafer edge](https://semiengineering.com/defect-challenges-grow-at-the-wafer-edge). "
           "Confirm with the fab's process engineers: every line has its own habits.")

# ---------------------------------------------------------------- 2. commonality
st.header("2. Which tool do the affected wafers have in common?")
up = st.file_uploader("Route history from your MES (CSV: lot, step, tool, and optionally chamber and area)", type=["csv"])
if up is not None:
    try:
        routes = load_routes(up.getvalue().decode("utf-8-sig")); src = up.name
    except Exception as e:
        st.error(f"Could not read that route file: {e}"); st.stop()
else:
    routes = load_routes(open(DEMO_ROUTES).read()); src = None
if src is None:
    st.info("Showing SIMULATED routes. No public wafer dataset has route history, so each demo lot was given a made-up "
            "8-step flow with tools drawn at random, and one cause was planted: lots with many Edge-Loc wafers were "
            "mostly sent through etch tool ETCH-02, chamber B. The wafer calls are the tool's real calls on WM-811K. "
            "Upload your own route file to analyse real routes.", icon="ℹ️")
if use_demo and src is not None:
    st.caption("Your routes are matched against the demo history's lots. Score your own files so the history holds your lots.")

lots_all = [l for l, _ in trends._lots(rows)]
matched = [l for l in lots_all if str(l) in routes]
if not matched:
    st.warning(f"None of the {len(lots_all):,} lots in the history appear in the route file. Check that the lot column uses the same lot ids.")
    st.stop()
c1, c2 = st.columns([1, 2])
n_last = c1.select_slider("Lots to analyse", options=sorted({min(v, len(matched)) for v in (30, 60, 120, 240, len(matched))}),
                          value=len(matched), format_func=lambda v: "all" if v == len(matched) else f"newest {v}",
                          help="A problem that started recently stands out better in the newest lots only.")
keep = set(matched[-n_last:]); rs = [r for r in rows if r["lot"] in keep]


@st.cache_data
def run_all(key, _rs, _routes):
    return commonality.analyse_all(_rs, _routes)


R = run_all((path, src, n_last, len(rows)), rs, routes)
with_sus = [t for t in trends.TYPES if R[t]["suspects"]]
default = min(with_sus, key=lambda t: R[t]["suspects"][0]["p_adj"]) if with_sus else max(trends.TYPES, key=lambda t: R[t]["with_type"])
t2 = c2.selectbox("Defect type", trends.TYPES, index=trends.TYPES.index(default),
                  format_func=lambda t: t + (f"  ({len(R[t]['suspects'])} suspect)" if R[t]["suspects"] else ""), key="ctype")
r = R[t2]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Lots with routes", f"{r['lots']:,}"); m2.metric("Wafers", f"{r['wafers']:,}")
m3.metric(f"Wafers with {t2}", f"{r['with_type']:,} ({r['rate']:.1%})")
m4.metric("Lots that clearly carry it", r.get("lots_with_type", 0))

if not r["suspects"]:
    st.success(f"No tool or chamber stands out for {t2}. Its wafers are spread over the tools about as chance would spread them.")
for s in r["suspects"]:
    fit = (f" That is one of the usual places for {t2} (step 1)." if s["fits_shape"]
           else f" Not one of the usual areas for {t2}, so worth a second look before acting.")
    st.error(f"**Suspect: {s['name']}** ({s['area'] or 'process area unknown'}). {s['with_type']} of {s['wafers']:,} wafers "
             f"that ran on it have {t2} ({s['rate']:.1%}), against {s['rate_elsewhere']:.1%} on the other tools at this step; "
             f"{s['lots_with_type']} of its {s['lots']} lots clearly carry it. Chance of a gap this big by luck, "
             f"after allowing for {r['n_tests']} tools and chambers tested: {s['p_adj']:.0e}." + fit)
    if s.get("also"): st.caption("Also stands out: " + ", ".join(s["also"]) + " (same tool, so counted as one suspect).")
    if s["confounded_with"]:
        st.warning("These ran almost the same lots, so this data cannot tell them apart from the suspect: "
                   + ", ".join(s["confounded_with"]) + ". Check them too, or look at lots that split between them.")
if r["suspects"]:
    st.caption("A suspect is where to look, not proof of the cause. Confirm with the tool's logs and sensor data "
               "(chamber hours, particle counts, maintenance records) before taking it down.")

cand = pd.DataFrame(r["candidates"])
if not cand.empty:
    step = r["suspects"][0]["step"] if r["suspects"] else cand.iloc[0]["step"]
    st.subheader(f"Share of wafers with {t2}, by tool at '{step}'")
    sub = cand[cand.step == step].copy(); sub["suspect"] = sub["name"].isin([s["name"] for s in r["suspects"]])
    sub["label"] = sub.apply(lambda x: x["tool"] + (f" / {x['chamber']}" if x["chamber"] else ""), axis=1)
    ch = (alt.Chart(sub).mark_bar().encode(
        x=alt.X("rate:Q", axis=alt.Axis(format="%"), title=f"wafers with {t2}"),
        y=alt.Y("label:N", sort=None, title=None),
        color=alt.condition("datum.suspect", alt.value("#c0392b"), alt.value("#4c78a8")),
        tooltip=["label", "lots", "wafers", "with_type", alt.Tooltip("rate", format=".1%")])
        + alt.Chart(pd.DataFrame({"r": [r["rate"]]})).mark_rule(color="#999", strokeDash=[4, 3]).encode(x="r:Q"))
    st.altair_chart(ch.properties(height=28 * len(sub) + 20), width="stretch")
    st.caption("Grey dashed line: the share over all wafers. Tool rows include all its chambers.")
    with st.expander("All tools and chambers, most unusual first"):
        show = cand.head(25)[["name", "area", "lots", "wafers", "with_type", "rate", "rate_elsewhere", "p_adj", "fits_shape"]].copy()
        show["rate"] = (100 * show["rate"]).round(2).astype(str) + "%"; show["rate_elsewhere"] = (100 * show["rate_elsewhere"]).round(2).astype(str) + "%"
        show["p_adj"] = show["p_adj"].map(lambda p: f"{p:.1e}")
        st.dataframe(show.rename(columns={"name": "Tool / chamber", "area": "Area", "lots": "Lots", "wafers": "Wafers", "with_type": f"With {t2}",
                                          "rate": "Rate", "rate_elsewhere": "Rate on other tools", "p_adj": "p (adjusted)", "fits_shape": "Usual area for shape"}),
                     hide_index=True, width="stretch")

with st.expander("How it works, and how well it works"):
    st.markdown(f"""
For the chosen defect type, every tool (and every tool chamber) at every step is compared with the other tools at the
same step: what share of its wafers have the type? Wafers in a lot travel together, so the test allows for lot-to-lot
spread, and a suspect must also stand out in the number of lots that clearly carry the type. The chance of a gap by
luck is corrected for the number of tools tested. Settings: `{json.dumps(commonality.CFG)}`.

The route file needs one row per lot and step: `lot, step, tool`, plus optional `chamber` and `area` (Lithography,
Etch, Deposition, CMP, Wet clean, Implant, Thermal, Handling, Test). Without `area`, it is guessed from the step name.
Most MES systems can export this as a lot history or WIP history report.""")
    if os.path.exists(EVAL):
        E = json.load(open(EVAL))
        st.markdown(f"**Tested on simulated routes** over the demo's real calls ({E['lots']} lots, {E['wafers']:,} wafers). "
                    f"With no planted cause, {E['null']['with_any_suspect']} of {E['null']['analyses']} analyses named any suspect. "
                    "With one tool made bad, adding the defect to a share of its wafers:")
        st.dataframe(pd.DataFrame([{"Bad for": f"{p['bad_lots']} lots", "Analysed": p["analysed"], "Extra wafers with the type": f"{p['added_rate']:.0%}",
                                    "Bad tool named first": f"{p['found_top']:.0%}", "An innocent tool named": f"{p['any_wrong_suspect']:.1%}"}
                                   for p in E["planted"]]), hide_index=True, width="stretch")
        st.caption("Simulated routes only. Real fabs balance lots over tools less randomly, which can make tools harder to tell apart.")
