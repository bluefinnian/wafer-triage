"""Shared look of the app: page header, stat tiles and wafer drawings, used by every page.

Wafer maps are drawn as wafers: transparent outside the dies, stretched to the round shape they have in the fab (die
grids such as 30x34 come from dies that are not square), passing dies quiet and failing dies loud. The HTML inherits
the theme's text colour, so it works in the light and the dark theme."""
import base64, collections, hashlib, html, io, time
import numpy as np
import streamlit as st
from PIL import Image

PASS, FAIL = (156, 182, 200), (212, 66, 47)
PASS_HEX, FAIL_HEX, DATA_HEX, MUTED_HEX = "#9cb6c8", "#d4422f", "#2f86bf", "#8496a1"   # DATA: chart marks, readable on both themes
COLOURS = np.array([(0, 0, 0, 0), PASS + (255,), FAIL + (255,)], np.uint8)

CSS = """<style>
[data-testid="stMainBlockContainer"] { padding-top: 3.25rem; max-width: 1240px; }
.wt-lead { font-size: 1.08rem; line-height: 1.55; max-width: 68ch; text-wrap: pretty; margin: -.35rem 0 .5rem; opacity: .82; }
.wt-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); margin: .25rem 0 .75rem;
  border: 1px solid color-mix(in srgb, currentColor 16%, transparent); border-radius: 8px; overflow: hidden; }
.wt-tiles > div { padding: .8rem 1.1rem .85rem; box-shadow: 1px 1px 0 color-mix(in srgb, currentColor 16%, transparent); }
.wt-tiles b { display: block; font-size: 1.85rem; font-weight: 600; line-height: 1.2; font-variant-numeric: tabular-nums; }
.wt-tiles span { font-size: .875rem; opacity: .75; }
.wt-grid { display: grid; gap: 1.4rem 1.1rem; margin: .35rem 0 1rem; }
.wt-grid figure { margin: 0; min-width: 0; }
.wt-wafer { position: relative; display: block; aspect-ratio: 1; padding: 4.5%; box-sizing: border-box; }
.wt-wafer.round { border-radius: 50%; border: 1px solid color-mix(in srgb, currentColor 28%, transparent);
  background: color-mix(in srgb, currentColor 5%, transparent); }
.wt-wafer.flag { border: 2px solid #d4422f; }
.wt-wafer img { display: block; width: 100%; height: 100%; object-fit: contain; }
.wt-wafer.round img { object-fit: fill; }
.wt-grid figcaption { margin-top: .55rem; text-align: center; font-size: .875rem; line-height: 1.35; overflow-wrap: anywhere; }
.wt-grid figcaption strong { display: block; font-weight: 600; }
.wt-grid figcaption span { display: inline-block; opacity: .72; font-variant-numeric: tabular-nums; }
.wt-key { display: flex; flex-wrap: wrap; gap: .3rem 1.1rem; font-size: .875rem; margin: .1rem 0 .4rem; }
.wt-key i { display: inline-block; width: .8em; height: .8em; border-radius: 2px; margin-right: .4em; vertical-align: -.05em; }
.wt-key i.line { height: 0; border-top: 2px solid; border-radius: 0; width: 1.3em; vertical-align: .25em; background: none; }
.wt-key i.triangle { clip-path: polygon(50% 0, 100% 100%, 0 100%); border-radius: 0; }
</style>"""


CHUNK = 10   # wafers scored between two updates of the progress bar


def join_scored(parts, no_review):
    """Results of Triage.triage on consecutive CHUNKs -> the list it returns for the whole batch, same order."""
    rows = [{**r, "index": r["index"] + i * CHUNK} for i, p in enumerate(parts) for r in p]
    rows.sort(key=lambda r: r["index"])
    return sorted(rows, key=(lambda r: -r["p_any_defect"]) if no_review else (lambda r: (r["route"] != "human", -r["needs_human"])))


def score(tri, maps, no_review):
    """Triage.triage on every map, a chunk at a time with a progress bar. Call it from the page itself, not from a
    cached function: in the browser build the pause lets the page draw the bar."""
    parts, n, bar = [], len(maps), st.progress(0.0, text="Scoring %d wafers" % len(maps))
    for i in range(0, n, CHUNK):
        time.sleep(0.02); parts.append(tri.triage(maps[i:i + CHUNK])[0]); k = min(i + CHUNK, n)
        bar.progress(k / n, text="Scored %d of %d wafers" % (k, n))
    bar.empty(); return join_scored(parts, no_review)


def unique(names):
    """The same names, with " (2)", " (3)" added to repeats, so that two wafers never share a name."""
    seen, out = collections.Counter(), []
    for n in names:
        new = n
        while new in seen: seen[n] += 1; new = "%s (%d)" % (n, seen[n])
        seen[new] += 1; out.append(new)
    return out


def fingerprint(files):
    """Short id of the (name, bytes) files given: changes when a file changes, even under the same name."""
    h = hashlib.sha1()
    for n, d in files: h.update(repr((n, len(d))).encode()); h.update(d)
    return h.hexdigest()[:12]


def page(title, lead, tab=None):
    """Page setup and header. lead is one or two plain sentences (our own text, not user input)."""
    st.set_page_config(page_title=tab or title, page_icon=":material/lens_blur:", layout="wide")
    st.html(CSS)
    st.title(title, anchor=False)
    st.html('<p class="wt-lead">%s</p>' % lead)


def tiles(*pairs):
    """Row of numbers: (label, value) pairs."""
    st.html('<div class="wt-tiles">%s</div>' % "".join(
        "<div><b>%s</b><span>%s</span></div>" % (html.escape(str(v)), html.escape(str(k))) for k, v in pairs))


def key(*items):
    """Colour key: (colour, label) or (colour, label, "line" | "dashed" | "triangle")."""
    out = []
    for c, label, *kind in items:
        if kind == ["triangle"]: mark = '<i class="triangle" style="background:%s"></i>' % c
        elif kind: mark = '<i class="line" style="border-color:%s;border-top-style:%s"></i>' % (c, "dashed" if kind[0] == "dashed" else "solid")
        else: mark = '<i style="background:%s"></i>' % c
        out.append("<span>%s%s</span>" % (mark, html.escape(str(label))))
    st.html('<div class="wt-key">%s</div>' % "".join(out))


def percent_column(label=None):
    """Table column for values already in percent."""
    return st.column_config.ProgressColumn(label, format="%.1f%%", min_value=0, max_value=100, color=DATA_HEX)


def pass_fail_key():
    key((FAIL_HEX, "failing die"), (PASS_HEX, "passing die"))


def is_full_wafer(m):
    """Does the map fill its box the way a disc does (78.5%)? If not (a partial map), it is drawn as it is, not made round."""
    m = np.asarray(m); share = (m > 0).mean()
    return min(m.shape) >= 8 and 0.68 <= share <= 0.93 and 0.5 <= m.shape[0] / m.shape[1] <= 2


def _png(rgba, px, round_, gaps):
    """RGBA array, one entry per die -> data URI about px pixels across; gaps leaves a thin line between dies."""
    h, w = rgba.shape[:2]
    sy, sx = (max(1, round(px / h)), max(1, round(px / w))) if round_ else [max(1, round(px / max(h, w)))] * 2
    img = np.repeat(np.repeat(rgba, sy, 0), sx, 1)
    if gaps and min(sx, sy) >= 6:
        g = max(1, min(sx, sy) // 9)
        for i in range(g): img[i::sy] = 0; img[:, i::sx] = 0
    f = io.BytesIO(); Image.fromarray(img, "RGBA").save(f, "PNG"); return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def wafer(m, px=300, colours=None, flag=False, alt="wafer map", gaps=False):
    """HTML for one wafer. colours: optional HxWx3 array with a colour per die (the bin view)."""
    m = np.clip(np.asarray(m), 0, 2); rgba = COLOURS[m]
    if colours is not None: rgba = np.dstack([colours, np.where(m > 0, 255, 0)]).astype(np.uint8)
    round_ = is_full_wafer(m)
    cls = "wt-wafer" + (" round" if round_ else "") + (" flag" if flag else "")
    return '<div class="%s"><img alt="%s" src="%s"></div>' % (cls, html.escape(alt, quote=True), _png(rgba, px, round_, gaps))


def show_wafer(m, px=1200, max_width=440, **kw):
    """One large wafer with the gaps between dies drawn (rendered well above screen size, so they scale down evenly)."""
    st.html('<div style="max-width:%dpx">%s</div>' % (max_width, wafer(m, px, gaps=True, **kw)))


def gallery(items, width=130, px=300):
    """Grid of wafers that reflows to the screen. items: dicts with map, title, and optionally note and flag."""
    out = []
    for it in items:
        t, n = html.escape(str(it["title"])), html.escape(str(it.get("note", "")))
        out.append("<figure>%s<figcaption><strong>%s</strong><span>%s</span></figcaption></figure>"
                   % (wafer(it["map"], px, flag=it.get("flag", False), alt="wafer map, %s %s" % (it["title"], it.get("note", ""))), t, n))
    st.html('<div class="wt-grid" style="grid-template-columns:repeat(auto-fill,minmax(%dpx,1fr))">%s</div>' % (width, "".join(out)))
