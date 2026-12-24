"""Read a plain picture of a wafer map (PNG, JPEG, BMP, GIF: a screenshot or an exported plot) into a die grid with the
WM-811K codes 0 = off wafer, 1 = good die, 2 = failing die. Pillow + NumPy only, so it also runs in the browser.

Steps:
 1. Colours are quantised; the background is the commonest colour along the picture's border.
 2. The remaining colours are split into two groups (k-means in RGB). The group that is redder is "failing" unless the
    caller says otherwise (fail_rgb=...), because most tools draw failing dies red/orange and passing dies green/blue.
 3. The picture is cropped to the wafer (rows and columns that are mostly not background), dropping titles and axes.
 4. The die pitch in x and in y is found from where the colour changes: changes fall on die borders, so their
    positions repeat with the pitch. For each candidate pitch the phase concentration of the change positions is
    scored; every divisor of the true pitch scores as high as the pitch itself, so the largest high-scoring pitch wins.
 5. Each die is read from the middle of its cell by majority vote.

read_image() returns (map, info). info holds the pitch, grid size, colours used and a 0-1 'grid_confidence'; the
caller can override the number of dies across/down (dies_x, dies_y) when the estimate is wrong."""
import io
import numpy as np


def _load_rgb(src, max_side=1600):
    from PIL import Image
    try: im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src); im.load()
    except (OSError, SyntaxError, Image.DecompressionBombError): raise ValueError("not a picture that can be opened, or it is cut off") from None
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    im = im.convert("RGB")
    if max(im.size) > max_side:
        s = max_side / max(im.size); im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.NEAREST)
    return np.asarray(im, dtype=np.int16)


def _kmeans2(C, w, iters=20):
    """Two-group weighted k-means on colours C (n,3) with weights w; returns centres (2,3) and labels."""
    C = C.astype(float); i0 = int(np.argmax(w)); d = ((C - C[i0]) ** 2).sum(1); i1 = int(np.argmax(d * np.sqrt(w)))
    cen = np.stack([C[i0], C[i1]])
    for _ in range(iters):
        lab = ((C[:, None] - cen[None]) ** 2).sum(2).argmin(1)
        new = np.stack([(C[lab == k] * w[lab == k, None]).sum(0) / max(w[lab == k].sum(), 1e-9) if (lab == k).any() else cen[k] for k in range(2)])
        if np.allclose(new, cen): break
        cen = new
    return cen, lab


def _redness(c):
    r, g, b = c; return r - (g + b) / 2


def _mode3(lab):
    """Remove isolated specks (JPEG noise): a pixel that agrees with at most 1 neighbour takes the 3x3 majority."""
    H, W = lab.shape; P = np.pad(lab, 1, mode="edge"); cnt = np.zeros((3, H, W), np.int16)
    for dy in range(3):
        for dx in range(3):
            v = P[dy:dy + H, dx:dx + W]
            for k in range(3): cnt[k] += v == k
    out = cnt.argmax(0).astype(np.uint8)
    own = np.take_along_axis(cnt, lab[None].astype(np.int64), 0)[0]
    return np.where((own <= 2) & (cnt.max(0) >= 5), out, lab)    # only isolated specks change


def _classify(img, fail_rgb=None, good_rgb=None):
    q = (img // 16).astype(np.int32); key = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    border = np.concatenate([key[0], key[-1], key[:, 0], key[:, -1]])
    bg_key = np.bincount(border).argmax()
    # count colours only where a pixel's 2x2 block has the same colour: solid die areas count, thin text,
    # axes, frame lines and JPEG fringes do not
    # (compared on a coarse 3-bit-per-channel colour so JPEG noise inside a die does not break it)
    q3 = (img // 32).astype(np.int32); k3 = (q3[..., 0] << 6) | (q3[..., 1] << 3) | q3[..., 2]
    inner = np.zeros(key.shape, bool)
    inner[:-1, :-1] = (k3[:-1, :-1] == k3[1:, :-1]) & (k3[:-1, :-1] == k3[:-1, 1:]) & (k3[:-1, :-1] == k3[1:, 1:])
    if inner.sum() < 50: inner[:] = True
    keys, counts = np.unique(key[inner], return_counts=True)
    cols = np.stack([(keys >> 8) & 15, (keys >> 4) & 15, keys & 15], 1) * 16 + 8
    bgc = (np.array([(bg_key >> 8) & 15, (bg_key >> 4) & 15, bg_key & 15]) * 16 + 8).astype(float)
    # colours close to the background (anti-aliasing, grid lines in the background colour) count as background
    is_bg = np.sqrt(((cols - bgc) ** 2).sum(1)) < 40
    fg = ~is_bg & (counts > counts[~is_bg].sum() * 0.002 if (~is_bg).any() else False)
    if fg.sum() == 0: raise ValueError("Could not find a wafer: the picture is a single colour")
    if fail_rgb is not None and good_rgb is not None:
        cen = np.array([good_rgb, fail_rgb], float); good_k, fail_k = 0, 1
    elif fg.sum() == 1:
        cen = np.stack([cols[fg][0], cols[fg][0]]).astype(float); good_k, fail_k = 0, 0
    else:
        cen, grp = _kmeans2(cols[fg], counts[fg].astype(float))
        if fail_rgb is not None:
            fail_k = int(((cen - np.array(fail_rgb)) ** 2).sum(1).argmin())
        else:
            red = [_redness(c) for c in cen]
            fail_k = int(np.argmax(red)) if abs(red[0] - red[1]) > 30 else int(np.argmin([counts[fg][grp == k].sum() for k in (0, 1)]))
        good_k = 1 - fail_k
    # every pixel -> nearest of background / good / fail
    P = img.reshape(-1, 3).astype(float)
    ref = np.stack([bgc, cen[good_k], cen[fail_k]])
    d2 = ((P[:, None] - ref[None]) ** 2).sum(2)
    lab = d2.argmin(1).astype(np.uint8)
    lab[d2.min(1) > 110 ** 2] = 0          # text, axes and frame lines match none of the three colours: treat as background
    lab = lab.reshape(img.shape[:2])
    if good_k == fail_k:   # one wafer colour only: all dies one class (good unless it is clearly red)
        lab[lab == 2] = 1 if _redness(cen[0]) < 60 else 2
        if _redness(cen[0]) >= 60: lab[lab == 1] = 2
    return lab, dict(background=bgc.astype(int).tolist(), good=cen[good_k].astype(int).tolist(), fail=cen[fail_k].astype(int).tolist(),
                     single_colour=bool(good_k == fail_k))


def _crop(lab):
    on = lab > 0
    rc, cc = on.sum(1), on.sum(0)
    rows = np.flatnonzero(rc >= 1); cols = np.flatnonzero(cc >= 1)
    if len(rows) == 0 or len(cols) == 0: raise ValueError("No wafer found in the picture")
    # keep the longest run of wafer rows/columns (drops a legend or title separated by background)
    def run(ix):
        br = np.flatnonzero(np.diff(ix) > 3); starts = np.r_[0, br + 1]; ends = np.r_[br, len(ix) - 1]
        k = int(np.argmax(ends - starts)); return ix[starts[k]], ix[ends[k]] + 1
    r0, r1 = run(rows); c0, c1 = run(cols)
    return lab[r0:r1, c0:c1], (int(r0), int(c0))


def _pitch(lab, axis):
    """Die pitch (pixels) and phase along one axis, from the positions of colour changes."""
    a = lab if axis == 1 else lab.T
    ch = (a[:, 1:] != a[:, :-1]).sum(0).astype(float)          # changes between column x and x+1, summed over rows
    n = a.shape[1]; pos = np.arange(n - 1) + 1.0
    if ch.sum() == 0: return 1.0, 0.0, 0.0
    best = []
    for p in np.arange(1.5, max(2.0, n / 6), 0.02):
        z = (ch * np.exp(2j * np.pi * pos / p)).sum() / ch.sum(); best.append((p, abs(z), np.angle(z)))
    S = np.array([b[1] for b in best]); top = S.max()
    if top < 0.5 and not (top >= 0.12 and top > 4 * np.median(S)):
        return 1.0, 0.0, 1.0 - float(top)                    # no repeat: one pixel per die
    ok = [b for b in best if b[1] >= 0.85 * top]
    p, s, ph = max(ok, key=lambda b: b[0])
    return float(p), float(ph / (2 * np.pi) * p % p), float(s)


def _refine(lab, axis, n_est):
    """Pick the die count near the estimate whose cell borders (k * size / n) best match where the colour changes."""
    a = lab if axis == 1 else lab.T; L = a.shape[1]
    ch = (a[:, 1:] != a[:, :-1]).sum(0).astype(float); pos = np.arange(L - 1) + 1.0
    if n_est < 3 or ch.sum() == 0: return max(1, int(round(n_est)))
    best = None
    for n in range(max(1, int(np.floor(n_est)) - 1), int(np.ceil(n_est)) + 2):
        p = L / n; d = np.abs(((pos + 0.5 * p) % p) - 0.5 * p)    # distance of each change to the nearest border
        score = (ch * (d <= max(0.75, 0.15 * p))).sum() / ch.sum()
        key = (round(score, 3), -abs(n - n_est))                # ties go to the count closest to the estimate
        if best is None or key > best[0]: best = (key, n)
    return best[1]


def read_image(src, fail_rgb=None, good_rgb=None, dies_x=None, dies_y=None):
    img = _load_rgb(src)
    raw, colours = _classify(img, fail_rgb, good_rgb)
    raw, off = _crop(raw)
    clean = _mode3(raw)                       # JPEG specks removed; used for the pitch, and for reading dies of 3+ pixels
    H, W = raw.shape
    px, phx, sx = _pitch(clean, 1); py, phy, sy = _pitch(clean, 0)
    if px == 1.0 and py == 1.0:               # also try the unfiltered picture (one pixel per die loses dies to the filter)
        px2, _, sx2 = _pitch(raw, 1); py2, _, sy2 = _pitch(raw, 0)
        if px2 > 1 and py2 > 1: px, sx, py, sy = px2, sx2, py2, sy2
    if not (0.5 <= px / py <= 2.0):           # one axis failed: dies are rarely more than 2:1, so borrow the surer axis
        if sx >= sy: py, sy = px, sx * 0.8
        else: px, sx = py, sy * 0.8
    lab = clean if min(px, py) >= 2.5 else raw
    if dies_x: px, phx = W / dies_x, 0.0
    if dies_y: py, phy = H / dies_y, 0.0
    # the crop runs from the outer edge of the first die to the outer edge of the last, so whole cells tile it
    nx = int(dies_x) if dies_x else _refine(lab, 1, W / px); ny = int(dies_y) if dies_y else _refine(lab, 0, H / py)
    px, py = W / nx, H / ny
    m = np.zeros((ny, nx), np.uint8)
    for i in range(ny):
        a0, a1 = int(i * py + 0.25 * py), max(int(i * py + 0.25 * py) + 1, int(np.ceil(i * py + 0.75 * py)))
        for j in range(nx):
            b0, b1 = int(j * px + 0.25 * px), max(int(j * px + 0.25 * px) + 1, int(np.ceil(j * px + 0.75 * px)))
            c = np.bincount(lab[a0:a1, b0:b1].ravel(), minlength=3)
            m[i, j] = 0 if c[0] > c[1] + c[2] else (2 if c[2] > c[1] else 1)
    # drop all-background border rows/columns
    r = np.flatnonzero(m.any(1)); c = np.flatnonzero(m.any(0))
    m = m[r[0]:r[-1] + 1, c[0]:c[-1] + 1] if len(r) and len(c) else m
    conf = float(min(sx, sy)) if not (dies_x and dies_y) else 1.0
    info = dict(colours=colours, pitch_px=[round(py, 2), round(px, 2)], grid=list(m.shape), grid_confidence=round(conf, 3),
                crop_offset=list(off), n_die=int((m > 0).sum()), n_fail=int((m == 2).sum()))
    return m, info
