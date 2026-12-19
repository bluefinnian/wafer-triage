"""Trends: is a defect type showing up on more wafers than usual for a product or a tester?
Reads the history store that every scoring run writes to (WT_DB, default runs/history.sqlite). Until that holds
data, a demo history from WM-811K is shown (testers and times simulated, plus one simulated scratch problem)."""
import os, sys, collections
import pandas as pd
import altair as alt
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import trends, process_causes
from results_store import Store

st.set_page_config(page_title="Trends", layout="wide")
DB = os.environ.get("WT_DB", os.path.join(ROOT, "runs", "history.sqlite")); DEMO = os.path.join(ROOT, "app", "demo_history.sqlite")


@st.cache_data(ttl=60)
def load(path, mtime):
    return Store(path).rows()


@st.cache_data
def history_of_alerts(rows_key, _rows):
    """Run the alert rule lot by lot for every group, as it would have run live."""
    out = []; G = trends.groups(_rows); n_tests = len(G) * len(trends.TYPES)   # same false-alarm split as the live alerts
    for (kind, val), rs in G.items():
        L = trends._lots(rs)
        for a in trends.scan(rs, n_tests=n_tests):
            lot, ws = L[a["step"]]
            out.append({"time": ws[0]["start_time"], "group": "all wafers" if kind == "all" else f"{kind} {val}", "kind": kind, "value": val,
                        "defect_type": a["defect_type"], "lots": ", ".join(str(l)[:10] for l in a["lots"]), "wafers": a["wafers"],
                        "with_type": a["with_type"], "rate": a["rate"], "usual_rate": a["baseline_rate"], "p_value": a["p_value"]})
    return pd.DataFrame(out)


use_demo = not (os.path.exists(DB) and os.path.getsize(DB) > 0 and Store(DB).rows())
path = DEMO if use_demo else DB
rows = load(path, os.path.getmtime(path))
st.title("Trends and alerts")
if use_demo:
    st.info("Showing a demo history: WM-811K wafers with the tool's own calls. WM-811K has no testers or times, so those are "
            "simulated, and a scratch problem was added on tester T3 so you can see an alert. Score your own files "
            "(command line, API or drop folder) and this page switches to your history.", icon="ℹ️")
else:
    st.caption(f"History: {path}")
if not rows: st.stop()

lots_total = len({r["lot"] for r in rows}); now = trends.compute_alerts(rows)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Wafers in history", f"{len(rows):,}"); c2.metric("Lots", f"{lots_total:,}")
c3.metric("Alerts on the newest lot", len(now["alerts"])); c4.metric("New-pattern candidates", len(now["new_pattern_candidates"]))

if now["alerts"]:
    st.subheader("Open alerts")
    for a in now["alerts"]:
        st.error(f"**{a['defect_type']}** on {a['group']} {a['value']}: {a['with_type']} of {a['wafers']} wafers "
                 f"({a['rate']:.0%}) against a usual {a['baseline_rate']:.1%} over the {a['baseline_lots']} lots before. "
                 + process_causes.one_line(a["defect_type"]) + " See the Process causes page.")

H = history_of_alerts((path, len(rows), rows[-1]["id"]), rows)
st.subheader("Alert history")
st.caption("Every point where the rule would have fired, run lot by lot over the history. An alert means a defect type "
           "is on clearly more wafers in the newest lot(s) than in the 20 lots before, for that product or tester. "
           "It says where to look, not what caused it.")
if H.empty:
    st.success("No alerts anywhere in this history.")
else:
    # one row per event: the same lot can fire for all wafers, its product and its tester
    show = (H.sort_values("p_value").groupby(["time", "defect_type", "lots"], as_index=False)
            .agg(seen_in=("group", lambda g: ", ".join(sorted(g, key=lambda x: (x != "all wafers", x)))), wafers=("wafers", "min"),
                 with_type=("with_type", "min"), rate=("rate", "min"), usual_rate=("usual_rate", "max"), p_value=("p_value", "min"))
            .sort_values("time", ascending=False))
    show["rate"] = (100 * show["rate"]).round(1).astype(str) + "%"
    show["usual_rate"] = (100 * show["usual_rate"]).round(1).astype(str) + "%"; show["p_value"] = show["p_value"].map(lambda p: f"{p:.1e}")
    show["time"] = show["time"].str[:16].str.replace("T", " ")
    show = show.rename(columns={"time": "Lot start", "defect_type": "Defect type", "lots": "Lot(s)", "seen_in": "Seen in", "wafers": "Wafers",
                                "with_type": "With type", "rate": "Rate", "usual_rate": "Usual rate", "p_value": "p-value"})
    st.dataframe(show, hide_index=True, width="stretch", height=min(400, 38 + 35 * len(show)))

st.subheader("Defect rate per lot")
keys = [("all", "all")] + sorted(k for k in trends.groups(rows) if k[0] != "all")
names = ["all wafers" if k[0] == "all" else f"{k[0]} {k[1]}" for k in keys]
default = 0
if use_demo and "tester T3 (simulated)" in names: default = names.index("tester T3 (simulated)")   # the simulated scratch problem
elif not H.empty: default = names.index(H.sort_values("p_value").iloc[0]["group"])
g1, g2 = st.columns([2, 1])
gi = g1.selectbox("Product or tester", range(len(keys)), index=default, format_func=lambda i: names[i])
tdef = trends.TYPES.index("Scratch") if use_demo else trends.TYPES.index(H[H.group == names[gi]].sort_values("p_value").iloc[0]["defect_type"]) if not H.empty and (H.group == names[gi]).any() else 0
typ = g2.selectbox("Defect type", trends.TYPES, index=tdef)
kind, val = keys[gi]; rs = rows if kind == "all" else [r for r in rows if r.get(kind) == val]
L = trends._lots(rs); df = pd.DataFrame([{"time": ws[0]["start_time"], "lot": str(l)[:10], "wafers": len(ws),
                                           "rate": sum(typ in trends._types(r) for r in ws) / len(ws)} for l, ws in L])
df["usual rate (20 lots before)"] = df["rate"].shift(1).rolling(20, min_periods=5).mean()
al = H[(H.group == names[gi]) & (H.defect_type == typ)] if not H.empty else pd.DataFrame(columns=["time"])
df["alert"] = df["time"].isin(set(al["time"]))
x = alt.X("time:T", title="lot start time", axis=alt.Axis(format="%b %d", labelOverlap=True))
base = alt.Chart(df).encode(x=x, tooltip=["lot", "time", "wafers", alt.Tooltip("rate", format=".0%")])
chart = (base.mark_line(color="#4c78a8", point=alt.OverlayMarkDef(size=18)).encode(y=alt.Y("rate:Q", axis=alt.Axis(format="%"), title=f"wafers with {typ}"))
         + alt.Chart(df).mark_line(color="#999", strokeDash=[4, 3]).encode(x=x, y="usual rate (20 lots before):Q")
         + alt.Chart(df[df.alert]).mark_point(color="#c0392b", size=160, filled=True, shape="triangle-up").encode(x=x, y="rate:Q", tooltip=["lot", "time"]))
st.altair_chart(chart.properties(height=300), width="stretch")
st.caption("Blue: share of each lot's wafers with this type. Grey dashed: the usual share over the 20 lots before. Red triangles: alerts.")

st.subheader("New-pattern candidates")
st.caption("Recent wafers the tool could not place: unlike any labelled wafer, row stripes, an unknown product, or marked "
           "'New pattern' by a reviewer. Several from one tool or product may be a new problem worth a look.")
if now["new_pattern_candidates"]:
    st.dataframe(pd.DataFrame(now["new_pattern_candidates"]), hide_index=True, width="stretch")
else:
    st.write("None in the last 20 lots.")
with st.expander("Alert settings"):
    st.json(trends.CFG)
    st.caption("window: newest lots tested; small lots are pooled until min_window_wafers. baseline: lots before used as "
               "the usual rate. alpha: false-alarm level, split over every product, tester and type tested. min_count and "
               "ratio: at least this many wafers and this many times the usual rate. On WM-811K lots the rule fired "
               "about 3 times per 100 lots on unmodified data, and caught a 20% scratch problem within 3 lots in 95% of "
               "trials with lots of 10 or more wafers (reports/trends_eval.json).")
