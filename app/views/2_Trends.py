"""Trends: is a defect type showing up on more wafers than usual for a product or a tester?
Reads the history store that every scoring run writes to (WT_DB, default runs/history.sqlite). Until that holds
data, a demo history from WM-811K is shown (testers and times simulated, plus one simulated scratch problem)."""
import os, sys, collections
import pandas as pd
import altair as alt
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "app")]
import ui
import trends, process_causes
from results_store import Store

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
ui.page("Trends and alerts", "Is a defect type showing up on more wafers than usual? Every product and tester is watched lot by lot, "
        "and an alert fires when the newest lots clearly stand out from the 20 before.", tab="Trends")
if use_demo:
    st.info("Showing a demo history: WM-811K wafers with the tool's own calls. WM-811K has no testers or times, so those are "
            "simulated, and a scratch problem was added on tester T3 so you can see an alert. Score your own files "
            "(command line, API or drop folder) and this page switches to your history.", icon=":material/info:")
else:
    st.caption(f"History: {path}")
if not rows: st.stop()

lots_total = len({r["lot"] for r in rows}); now = trends.compute_alerts(rows)
ui.tiles(("Wafers in history", f"{len(rows):,}"), ("Lots", f"{lots_total:,}"),
         ("Alerts on the newest lot", len(now["alerts"])), ("New-pattern candidates", len(now["new_pattern_candidates"])))

if now["alerts"]:
    st.subheader("Open alerts", anchor=False)
    for a in now["alerts"]:
        st.error(f"**{a['defect_type']}** on {a['group']} {a['value']}: {a['with_type']} of {a['wafers']} wafers "
                 f"({a['rate']:.0%}) against a usual {a['baseline_rate']:.1%} over the {a['baseline_lots']} lots before. "
                 + process_causes.one_line(a["defect_type"]) + " See the Process causes page.")

H = history_of_alerts((path, len(rows), rows[-1]["id"]), rows)
st.subheader("Defect rate per lot", anchor=False)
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
ui.key((ui.DATA_HEX, f"share of the lot's wafers with {typ}", "line"), (ui.MUTED_HEX, "usual share over the 20 lots before", "dashed"), (ui.FAIL_HEX, "alert", "triangle"))
df["Lot start"] = pd.to_datetime(df["time"], format="mixed", utc=True, errors="coerce")   # files bring their own time formats
x = alt.X("Lot start:T", title=None, axis=alt.Axis(format="%b %d", labelOverlap=True, grid=False, tickCount=8))
y = alt.Y("rate:Q", title=None, axis=alt.Axis(format=".0%", tickCount=5, domain=False, ticks=False), scale=alt.Scale(domainMin=0, nice=True))
tips = [alt.Tooltip("lot", title="Lot"), alt.Tooltip("Lot start:T", format="%b %d, %H:%M"), alt.Tooltip("wafers", title="Wafers"),
        alt.Tooltip("rate", title=f"With {typ}", format=".0%"), alt.Tooltip("usual rate (20 lots before):Q", title="Usual", format=".1%"),
        alt.Tooltip("alert", title="Alert")]
near = alt.selection_point(nearest=True, on="pointerover", fields=["Lot start"], empty=False)
base = alt.Chart(df).encode(x=x)
chart = (base.mark_area(color=ui.DATA_HEX, opacity=0.12).encode(y=y)
         + base.mark_line(color=ui.MUTED_HEX, strokeDash=[4, 3], strokeWidth=1.5).encode(y="usual rate (20 lots before):Q")
         + base.mark_line(color=ui.DATA_HEX, strokeWidth=2).encode(y=y)
         + base.mark_rule(color=ui.MUTED_HEX).encode(opacity=alt.condition(near, alt.value(0.6), alt.value(0)), tooltip=tips).add_params(near)
         + base.mark_point(color=ui.DATA_HEX, size=70, filled=True).encode(y=y, opacity=alt.condition(near, alt.value(1), alt.value(0)))
         + alt.Chart(df[df.alert]).mark_point(color=ui.FAIL_HEX, size=150, filled=True, opacity=1, shape="triangle-up").encode(x=x, y=y, tooltip=tips))
st.altair_chart(chart.properties(height=320), width="stretch")

st.subheader("Alert history", anchor=False)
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
    st.dataframe(show, hide_index=True, width="stretch", height=min(400, 38 + 35 * len(show)),
                 column_config={"Seen in": st.column_config.TextColumn(width="medium")})

st.subheader("New-pattern candidates", anchor=False)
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
