"""Row-parity stripe check on the 40x40 product: is N10 periodic, how common, how labelled, which lots."""
import os, sys, json, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm import WM
d = WM("data")
prod = np.flatnonzero((d.height == 40) & (d.width == 40))
n10 = set(np.load("reports/novel/novel_N10_rows.npy").tolist())
def gap4(fr, r):
    # period-4 stripes: two rows fail, two rows mostly pass. Best phase gap between the pairs.
    best = (0.0, 0)
    for ph in range(4):
        a = ((r + ph) % 4) < 2
        if a.all() or (~a).all(): continue
        g = fr[a].mean() - fr[~a].mean()
        if g > best[0]: best = (g, ph)
    return best
def parity(m):
    w = m > 0; f = m == 2
    out = []
    for ax in (1, 0):  # rows then columns
        nd = w.sum(ax); nf = f.sum(ax); r = np.flatnonzero(nd > 0)
        g, ph = gap4(nf[r] / nd[r], r); out += [g, ph]
    return out, f.sum() / max(w.sum(), 1)
P = []; FF = []
for i in prod:
    p, ff = parity(d.map(i)); P.append(p); FF.append(ff)
P = np.array(P); FF = np.array(FF)
row_gap = P[:, 0]; col_gap = P[:, 2]
striped = row_gap >= 0.4
phase = P[:, 1].astype(int)
lab = d.label[prod]; lots = d.lot[prod]
res = {"product_maps": int(len(prod)), "product_lots": int(len(set(lots))), "product_labelled": int((lab != "").sum()),
 "striped_maps_rowgap4_ge_0.4": int(striped.sum()), "striped_share": float(striped.mean()),
 "striped_with_col_gap4_ge_0.4": int((striped & (col_gap >= 0.4)).sum()),
 "striped_phase_counts": np.bincount(phase[striped], minlength=4).tolist(),
 "striped_lots": int(len(set(lots[striped]))),
 "lots_where_all_wafers_striped": 0,
 "striped_in_N10_sample": int(sum(1 for i in prod[striped] if i in n10)),
 "N10_members_on_40x40": int(sum(1 for i in prod if i in n10)),
 "N10_members_striped": int(sum(1 for i, s in zip(prod, striped) if i in n10 and s)),
 "row_gap_hist": np.histogram(row_gap, bins=[0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.01])[0].tolist(),
 "labels_of_striped": {}, "labels_of_nonstriped_product": {}}
for s, key in [(striped, "labels_of_striped"), (~striped, "labels_of_nonstriped_product")]:
    u, c = np.unique(lab[s], return_counts=True); res[key] = {(k or "unlabelled"): int(v) for k, v in zip(u, c)}
# per lot: share striped
from collections import defaultdict
lt = defaultdict(lambda: [0, 0])
for l, s in zip(lots, striped): lt[l][0] += 1; lt[l][1] += int(s)
shares = np.array([v[1] / v[0] for v in lt.values() if v[1] > 0])
res["lots_where_all_wafers_striped"] = int((shares == 1).sum())
res["striped_lot_share_quantiles"] = np.quantile(shares, [.1, .5, .9]).round(2).tolist() if len(shares) else []
res["mean_fail_frac_striped"] = float(FF[striped].mean()); res["mean_fail_frac_other"] = float(FF[~striped].mean())
res["example_striped_lots_tok"] = [hashlib.sha1(str(l).encode()).hexdigest()[:8] for l in list({l for l in lots[striped]})[:5]]
json.dump(res, open("reports/native/stripe_check.json", "w"), indent=1)
print(json.dumps(res, indent=1))
# keep the striped maps (native) for routing checks, and draw one figure
sel = prod[striped]
np.savez_compressed("reports/native/striped_40x40.npz", rows=sel, maps=np.stack([d.map(i) for i in sel]).astype(np.uint8))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
cmap = ListedColormap(["#f2f2f2", "#7fa7d9", "#c0392b"])
rng = np.random.default_rng(3); ex = rng.choice(sel, 3, replace=False)
fig, ax = plt.subplots(1, 5, figsize=(16, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.6]})
for a, i in zip(ax[:3], ex):
    a.imshow(d.map(i), cmap=cmap, vmin=0, vmax=2, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title("striped, native 40x40", fontsize=8)
m = d.map(ex[0]); yy = (np.arange(32) * 40 // 32); xx = (np.arange(32) * 40 // 32)
ax[3].imshow(m[np.ix_(yy, xx)], cmap=cmap, vmin=0, vmax=2, interpolation="nearest"); ax[3].set_xticks([]); ax[3].set_yticks([]); ax[3].set_title("same map at 32x32 (model input)", fontsize=8)
# mean row failure profile, striped vs other maps of the product
def prof(ids):
    acc = np.zeros(40); n = np.zeros(40)
    for i in ids:
        m = d.map(i); w = (m > 0).sum(1); f = (m == 2).sum(1); r = w > 0; acc[r] += f[r] / w[r]; n[r] += 1
    return acc / np.maximum(n, 1)
oth = rng.choice(prod[~striped], 400, replace=False)
ax[4].plot(prof(rng.choice(sel, 400, replace=False)), "o-", color="#c0392b", ms=3, label="striped maps (n=1,452)")
ax[4].plot(prof(oth), "o-", color="#7fa7d9", ms=3, label="other maps of product")
ax[4].set_xlabel("die row"); ax[4].set_ylabel("share of dies failing"); ax[4].set_ylim(0, 1.05); ax[4].legend(fontsize=7, frameon=False)
ax[4].set_title("Row failure profile: 2 rows fail, 2 pass, repeating", fontsize=8)
for s in ("top", "right"): ax[4].spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("reports/native/stripes_40x40.png", dpi=100); plt.close(fig)
print("saved", len(sel))
