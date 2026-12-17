"""How well does image_map.read_image turn pictures back into die grids? Draws synthetic wafers (synth_wafer), renders
each as a picture in one of five styles, reads it back and compares with the true grid (after trimming empty border
rows/columns, which a picture cannot show). Styles: 0 matplotlib plot without axes, 1 plot with title and axes,
2 plot with grid lines between dies, 3-4 direct raster export with 1, 3, 5 or 8 pixels per die. Plots alternate
PNG and JPEG and use dpi 60/90/120; five colour schemes (light, white, dark background; red, orange, yellow fails).
Writes reports/synth/image_reader.json."""
import io, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb
from PIL import Image
from synth_wafer import Generator
from image_map import read_image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAL = [("#f2f2f2", "#7fa6d9", "#c0392b"), ("white", "#2ecc71", "#e74c3c"), ("black", "#3a7bd5", "#ffcc00"), ("#ffffff", "#cccccc", "#ff0000"), ("#ffffff", "#00a000", "#ff8000")]


def render(m, t, rng):
    pal = PAL[t % len(PAL)]; style = t % 5; fmt = "png" if (t // 5) % 2 else "jpeg"
    if style < 3:
        dpi = int(rng.choice([60, 90, 120])); fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(m, cmap=ListedColormap(pal), vmin=0, vmax=2, interpolation="nearest")
        if style == 1: ax.set_title("Lot X wafer 3")
        else: ax.axis("off")
        if style == 2:
            ax.axis("on"); ax.set_xticks(np.arange(-.5, m.shape[1], 1), minor=True); ax.set_yticks(np.arange(-.5, m.shape[0], 1), minor=True)
            ax.grid(which="minor", color=pal[0], lw=0.5); ax.tick_params(which="both", length=0); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
        b = io.BytesIO(); fig.savefig(b, format=fmt, dpi=dpi, facecolor=pal[0]); plt.close(fig)
        return b.getvalue(), dict(style=style, fmt=fmt, dpi=dpi)
    k = int(rng.choice([1, 3, 5, 8])); c = np.array([tuple(int(255 * v) for v in to_rgb(x)) for x in pal], np.uint8)
    b = io.BytesIO(); Image.fromarray(np.kron(c[m], np.ones((k, k, 1), np.uint8))).save(b, format="PNG")
    return b.getvalue(), dict(style=style, fmt="png", px_per_die=k)


if __name__ == "__main__":
    g = Generator(seed=77); rng = np.random.default_rng(0); res = []
    for t in range(500):
        m, lab, p = g.wafer(g.random_types(0.2))
        r = np.flatnonzero(m.any(1)); c = np.flatnonzero(m.any(0)); m = m[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
        data, how = render(m, t, rng)
        try:
            mm, info = read_image(data); ok = mm.shape == m.shape
            res.append(dict(how, grid_ok=bool(ok), die_accuracy=float((mm == m).mean()) if ok else None, conf=info["grid_confidence"]))
        except Exception as e:
            res.append(dict(how, grid_ok=False, die_accuracy=None, conf=0.0, error=str(e)))
    def summ(rs):
        ok = [r for r in rs if r["grid_ok"]]
        return {"n": len(rs), "grid_right": round(len(ok) / max(len(rs), 1), 3),
                "die_accuracy_when_grid_right": round(float(np.mean([r["die_accuracy"] for r in ok])), 4) if ok else None,
                "all_dies_right": round(sum(r["die_accuracy"] == 1.0 for r in ok) / max(len(rs), 1), 3)}
    out = {"all": summ(res),
           "png_plots": summ([r for r in res if r["style"] < 3 and r["fmt"] == "png"]),
           "jpeg_plots": summ([r for r in res if r["style"] < 3 and r["fmt"] == "jpeg"]),
           "raster_exports": summ([r for r in res if r["style"] >= 3]),
           "flagged_uncertain(conf<0.4)": summ([r for r in res if r["conf"] < 0.4]),
           "not_flagged(conf>=0.4)": summ([r for r in res if r["conf"] >= 0.4])}
    os.makedirs(f"{ROOT}/reports/synth", exist_ok=True); json.dump(out, open(f"{ROOT}/reports/synth/image_reader.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
