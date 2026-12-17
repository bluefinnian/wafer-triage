"""Try it on your own maps: drop in tester files (STDF, SEMI E142 XML, CSV die list), .npz maps or plain pictures of
wafer maps (PNG, JPEG, BMP, GIF) and get a call for every wafer, with the defect types found, in a few seconds.
In the browser build (Hugging Face Space, stlite) all reading and scoring happens inside the browser tab."""
import os, sys, io, csv, json, time, tempfile
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
try:
    import torch  # noqa: F401  (full install)
    from wt_infer import Triage
except ImportError:  # in-browser demo: NumPy twin of the same models (src/check_numpy_twin.py)
    from wt_infer_np import Triage
from fab_io import read_any
from image_map import read_image

IN_BROWSER = sys.platform == "emscripten"
DEMO = os.path.join(ROOT, "app", "demo_own")
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")
COL = np.array([[242, 242, 242], [127, 167, 217], [192, 57, 43]], np.uint8)

st.set_page_config(page_title="Try it on your own maps", layout="wide")


@st.cache_resource
def load():
    return Triage(os.path.join(ROOT, "models", "final"), no_review=True)


def is_image(name, data):
    return name.lower().endswith(IMG_EXT) or data[:8].startswith((b"\x89PNG", b"\xff\xd8", b"GIF8", b"BM", b"RIFF", b"II*\x00", b"MM\x00*"))


def picture(m, px=150):
    m = np.asarray(m); s = max(1, px // max(m.shape)); return np.repeat(np.repeat(COL[np.clip(m, 0, 2)], s, 0), s, 1)


st.title("Try it on your own maps")
if IN_BROWSER:
    st.success("**Your files stay on your computer.** This page runs entirely inside your browser tab (Python compiled to WebAssembly). "
               "Files you choose are read and scored in the tab and are never uploaded to any server, including this website's. "
               "To check: once the page has loaded, turn off Wi-Fi and drop a file in; it still works.")
else:
    st.success("**Your files stay on this machine.** This copy of the app runs on the computer that started it; files are read and scored "
               "there and sent nowhere else.")
st.markdown("Drop in one or more files. Accepted: **STDF V4** wafer-sort files (`.stdf`, `.std`), **SEMI E142** map XML, "
            "**CSV** die lists (columns `x`, `y` and `pass` or `bin`; optional `lot`, `wafer`, `product`), `.npz` maps (one 2-D array of "
            "0 = no die, 1 = pass, 2 = fail per wafer) and **pictures of wafer maps** (PNG, JPEG, BMP, GIF: an exported plot or a screenshot "
            "cropped to the map). Each wafer gets a call (defect or none), the defect types found, and a confidence.")

ss = st.session_state
c1, c2 = st.columns([3, 2])
ups = c1.file_uploader("Your wafer files", accept_multiple_files=True,
                       type=["stdf", "std", "xml", "e142", "csv", "txt", "npz", "png", "jpg", "jpeg", "bmp", "gif", "webp", "tif", "tiff"])
with c2:
    st.write("No files to hand? Use the examples: one STDF lot of 10 wafers, an E142 map, a CSV die list and two pictures, "
             "all drawn by the synthetic map generator (so the right answers are known).")
    if st.button("Use the example files"):
        ss.own_demo = True
    if os.path.isdir(DEMO):
        for f in sorted(os.listdir(DEMO)):
            if f != "truth.json":
                st.download_button("Download " + f, open(os.path.join(DEMO, f), "rb").read(), file_name=f, key="dl_" + f)

files = [(u.name, u.getvalue()) for u in ups] if ups else []
truth = {}
if not files and ss.get("own_demo"):
    files = [(f, open(os.path.join(DEMO, f), "rb").read()) for f in sorted(os.listdir(DEMO)) if f != "truth.json"]
    truth = json.load(open(os.path.join(DEMO, "truth.json")))
if not files:
    st.info("Waiting for files."); st.stop()

t0 = time.time()
names, maps, notes, problems, img_info = [], [], [], [], {}
for name, data in files:
    try:
        if is_image(name, data):
            o = ss.get("img_override", {}).get(name, {})
            kw = dict(dies_x=o.get("dies_x"), dies_y=o.get("dies_y"))
            if o.get("swap"):   # the reader picked the wrong colour as failing: swap the two die colours
                c0 = read_image(data)[1]["colours"]; kw.update(fail_rgb=c0["good"], good_rgb=c0["fail"])
            m, info = read_image(data, **kw)
            img_info[name] = (data, info)
            names.append(name); maps.append(m)
            notes.append("picture read as %dx%d dies%s" % (*m.shape, "" if info["grid_confidence"] >= 0.4 else "; die grid uncertain, please check"))
        else:
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, os.path.basename(name)); open(p, "wb").write(data)
                got = read_any(p)
            if not got: raise ValueError("no wafer maps found")
            for w in got:
                lot = w.meta.get("lot") or os.path.splitext(name)[0]; wid = w.meta.get("wafer") or str(len(names) + 1)
                names.append("%s/%s" % (lot, wid)); maps.append(w.map); notes.append(w.meta.get("source", name))
    except Exception as e:  # one unreadable file should not stop the rest
        problems.append("%s: %s" % (name, e))
for p in problems: st.error("Could not read " + p)
if not maps: st.stop()

tri = load()
rows, _ = tri.triage(maps)
elapsed = time.time() - t0
out = []
for r in sorted(rows, key=lambda r: r["index"]):
    i = r["index"]; m = maps[i]; pred = r["predicted"]; caution = ""
    call = r.get("defect_types") or pred
    if pred == "Unknown product":
        # the deployed tool holds back calls on grid sizes it never saw labelled; here we show the call with a caution
        caution = "grid size not in the training data: treat the call as a first guess"
    elif pred == "clean":
        call = "none"
    elif pred == "Row-stripe":
        call = "Row-stripe (alternating failing rows; not a trained class)"
    if r.get("reason", "").startswith("unverified"): caution = "unlike any training map: check it"
    row = {"wafer": names[i], "call": call if call else "none", "defect": call not in ("none", "", None),
           "p_any_defect": round(r["p_any_defect"], 3), "confidence": round(r["confidence"], 3), "caution": caution,
           "grid": "%dx%d" % m.shape, "dies": int((m > 0).sum()), "failing": int((m == 2).sum()), "source": notes[i]}
    if truth: row["true (example)"] = " + ".join(truth.get(names[i], ["?"]))
    out.append(row)

n_def = sum(o["defect"] for o in out)
m1, m2, m3 = st.columns(3)
m1.metric("Wafers", len(out)); m2.metric("Called a defect", n_def); m3.metric("Time to read and score", "%.1f s" % elapsed)
st.dataframe(out, hide_index=True, width="stretch")

buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
d1, d2 = st.columns(2)
d1.download_button("Download results (CSV)", buf.getvalue(), file_name="wafer_triage_results.csv")
d2.download_button("Download results (JSON)", json.dumps(out, indent=1), file_name="wafer_triage_results.json")

st.subheader("Maps, defects first")
order = sorted(range(len(out)), key=lambda k: -out[k]["p_any_defect"])
cols = st.columns(6)
for j, k in enumerate(order[:60]):
    cols[j % 6].image(picture(maps[k]), caption="%s: %s" % (out[k]["wafer"], out[k]["call"]))

if img_info:
    st.subheader("How your pictures were read")
    st.caption("A picture is turned into a die grid by finding the background, the passing and failing colours and the die size. "
               "Check that the grid on the right matches your picture. If it doesn't, set the number of dies across and down, "
               "or swap the colours, and the wafer is scored again.")
    for name, (data, info) in img_info.items():
        a, b, c = st.columns([2, 2, 3])
        a.image(data, caption=name, width=220)
        k = names.index(name); b.image(picture(maps[k], 220), caption="read as %d x %d dies" % tuple(maps[k].shape))
        with c:
            col = info["colours"]
            st.markdown("Failing colour: <span style='background:rgb%s'>&nbsp;&nbsp;&nbsp;&nbsp;</span> &nbsp; passing colour: "
                        "<span style='background:rgb%s'>&nbsp;&nbsp;&nbsp;&nbsp;</span> &nbsp; grid confidence %.2f"
                        % (tuple(col["fail"]), tuple(col["good"]), info["grid_confidence"]), unsafe_allow_html=True)
            o = ss.setdefault("img_override", {}).setdefault(name, {})
            with st.form("fix_" + name):
                dx = st.number_input("Dies across", 0, 400, int(o.get("dies_x") or maps[k].shape[1]), key="dx_" + name)
                dy = st.number_input("Dies down", 0, 400, int(o.get("dies_y") or maps[k].shape[0]), key="dy_" + name)
                sw = st.checkbox("Swap failing and passing colours", value=bool(o.get("swap")), key="sw_" + name)
                if st.form_submit_button("Re-read this picture"):
                    o.update(dies_x=int(dx) or None, dies_y=int(dy) or None, swap=sw); st.rerun()

with st.expander("What the calls mean and how far to trust them"):
    st.markdown(
        "- **Call**: every defect type the model finds (8 WM-811K types: Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch), "
        "or *none*. Overlapping patterns are named together, e.g. *Edge-Loc + Scratch*.\n"
        "- **p_any_defect**: the model's probability that the wafer carries any defect pattern. The call uses an automatic second check "
        "set for about a 1% miss rate on held-out WM-811K lots.\n"
        "- **Caution: grid size not in the training data.** The model was trained on WM-811K products and MixedWM38; your products will "
        "almost always be new sizes. On synthetic wafers of new sizes (reports/synth) the call is still usually right, but treat it as a "
        "first guess until it has been checked on your own wafers.\n"
        "- Pictures: the die grid is estimated from the picture; exported plots and PNG screenshots are read die-for-die in most cases, "
        "small JPEGs (under about 5 pixels per die) are less reliable and are marked *die grid uncertain*.")
