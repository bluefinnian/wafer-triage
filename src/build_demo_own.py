"""Example files for the "Try it on your own maps" page, all drawn by the synthetic generator (no WM-811K or
MixedWM38 data, so they can ship anywhere): one STDF lot, one SEMI E142 map, one CSV die list and two pictures
(a plot exported as PNG and a JPEG screenshot-style image). The truth for each wafer is in app/demo_own/truth.json."""
import io, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_wafer import Generator
from fab_io import write_stdf, write_e142, Wafer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "app", "demo_own")


def picture(m, path, fmt, px=9, grid=True, pal=((255, 255, 255), (46, 160, 67), (214, 48, 49))):
    from PIL import Image
    c = np.array(pal, np.uint8); img = np.kron(c[m], np.ones((px, px, 1), np.uint8))
    if grid:   # thin background-coloured lines between dies, as many tester tools draw them
        img[::px] = c[0]; img[:, ::px] = c[0]
    img = np.pad(img, ((30, 30), (30, 30), (0, 0)), constant_values=255)
    Image.fromarray(img).save(path, format=fmt, quality=85) if fmt == "JPEG" else Image.fromarray(img).save(path, format=fmt)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); g = Generator(seed=4242); truth = {}
    lot = [("01", []), ("02", ["Edge-Ring"]), ("03", []), ("04", ["Scratch"]), ("05", ["Edge-Loc"]), ("06", []),
           ("07", ["Center"]), ("08", ["Loc", "Scratch"]), ("09", []), ("10", ["Donut"])]
    wafers = []
    for wid, t in lot:
        m, lab, _ = g.wafer(t, grid=(38, 36), noise=0.02, contrast=0.9, edge_excl=0.0, flat=False); wafers.append((wid, m)); truth["SYN-LOT1/" + wid] = lab or ["none"]
    write_stdf(os.path.join(OUT, "SYN-LOT1.stdf"), wafers, lot="SYN-LOT1", product="SYNTH-A", tester="T1")
    m, lab, _ = g.wafer(["Edge-Loc"], grid=(30, 32), noise=0.015, contrast=0.9, flat=False)
    write_e142(os.path.join(OUT, "SYN-LOT2_w03.e142.xml"), Wafer(m, np.where(m == 2, 9, np.where(m == 1, 1, -1)).astype(np.int32),
               {"lot": "SYN-LOT2", "wafer": "03", "product": "SYNTH-B"}))
    truth["SYN-LOT2/03"] = lab
    m, lab, _ = g.wafer(["Center", "Edge-Ring"], grid=(47, 45), noise=0.02, contrast=0.9, flat=False)
    ys, xs = np.nonzero(m)
    with open(os.path.join(OUT, "SYN-LOT3_w07.csv"), "w") as f:
        f.write("lot,wafer,x,y,bin\n")
        for y, x in zip(ys, xs): f.write("SYN-LOT3,07,%d,%d,%d\n" % (x, y, 1 if m[y, x] == 1 else 7))
    truth["SYN-LOT3/07"] = lab
    m, lab, _ = g.wafer(["Scratch"], grid=(52, 50), noise=0.01, contrast=0.9, flat=False); picture(m, os.path.join(OUT, "scratch_plot.png"), "PNG"); truth["scratch_plot.png"] = lab
    m, lab, _ = g.wafer(["Donut"], grid=(34, 34), noise=0.02, contrast=0.9, flat=False)
    picture(m, os.path.join(OUT, "donut_screenshot.jpg"), "JPEG", px=10, grid=False, pal=((240, 240, 240), (120, 160, 215), (200, 50, 40))); truth["donut_screenshot.jpg"] = lab
    json.dump(truth, open(os.path.join(OUT, "truth.json"), "w"), indent=1)
    print(sorted(os.listdir(OUT)))
