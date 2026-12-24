"""Readers and writers for the file formats fabs already produce, so the triage tool needs no custom export.

Every reader returns a list of Wafer records:
  map  2-D uint8 array, 0 = no die, 1 = passing die, 2 = failing die (what the models use)
  bins 2-D int32 array of the original bin code per die (-1 = no die); for pass/fail-only inputs 1 = pass, 0 = fail
  meta dict: lot, wafer, product, tester, source, start_time (ISO, when the file has one), x0/y0 (grid origin)

Formats
- STDF V4 (wafer sort): FAR, MIR, WIR, PRR, WRR records; one map per WIR..WRR block. A die fails when PRR.PART_FLG
  bit 3 is set (the STDF V4 pass/fail flag), unless good_bins is given, then by HARD_BIN. Byte order from FAR.CPU_TYPE.
  A wafer whose end record is missing (file cut off) is left out, with a Python warning.
  Written from the public STDF V4 record layout; no third-party STDF library is used.
- SEMI E142 substrate map (XML, MapData root): BinCodeMap with BinCode elements carrying X/Y, or row strings with
  BinType ASCII/Decimal/HexaDecimal/Integer2. Pass/fail from BinDefinitions BinQuality (Good/Pass = pass), NullBin = no die.
  E142 has several schema revisions; this reads the common MapData layout, and unknown elements are ignored.
- CSV die list: one row per die with columns x, y and either pass (1/0, true/false, P/F) or bin; optional lot, wafer,
  product, tester, time. Good bins default to {1}. Comma, semicolon, tab or bar
  separated, any case, UTF-8, UTF-16 or Windows-1252 (table_text.py). A value that cannot be read is an error, never a fail."""
import os, struct, datetime, tempfile, warnings, zipfile, zlib
import xml.etree.ElementTree as ET
import numpy as np
from table_text import read_rows

MAX_CELLS = 4_000_000   # die grid of 2000 x 2000: far above any product, small enough to hold in memory
GOOD_WORDS = {"good", "pass", "passed"}


class Wafer:
    def __init__(self, map_, bins, meta):
        self.map, self.bins, self.meta = map_, bins, meta

    def __repr__(self):
        return "Wafer(%s/%s %dx%d, %d fail)" % (self.meta.get("lot"), self.meta.get("wafer"), *self.map.shape, int((self.map == 2).sum()))


def _check_size(h, w):
    if h * w > MAX_CELLS: raise ValueError("the die positions span a grid of %d x %d, too large to be one wafer (a wrong coordinate?)" % (h, w))


def _grid(xs, ys, fail, bins):
    xs, ys = np.asarray(xs, int), np.asarray(ys, int)
    x0, y0 = xs.min(), ys.min(); W, H = int(xs.max() - x0) + 1, int(ys.max() - y0) + 1; _check_size(H, W)
    m = np.zeros((H, W), np.uint8); b = np.full((H, W), -1, np.int32)
    # last test of a die wins (retests overwrite)
    m[ys - y0, xs - x0] = np.where(np.asarray(fail, bool), 2, 1); b[ys - y0, xs - x0] = bins
    return m, b, int(x0), int(y0)


# ---------------------------------------------------------------- STDF V4
class _Rd:
    def __init__(self, data, end): self.d, self.p, self.e = data, 0, end
    def u(self, fmt, n):
        if self.p + n > len(self.d): self.p = len(self.d); return None
        v = struct.unpack(self.e + fmt, self.d[self.p:self.p + n])[0]; self.p += n; return v
    def U1(self): return self.u("B", 1)
    def U2(self): return self.u("H", 2)
    def U4(self): return self.u("I", 4)
    def I2(self): return self.u("h", 2)
    def C1(self): v = self.u("c", 1); return v.decode("latin-1") if v else ""
    def Cn(self):
        n = self.U1()
        if not n: return ""
        s = self.d[self.p:self.p + n]; self.p += n; return s.decode("latin-1", "replace")


def _ts(t): return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat(timespec="seconds") if t else None


def read_stdf(path_or_bytes, good_bins=None):
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    src = "stdf" if isinstance(path_or_bytes, (bytes, bytearray)) else os.path.basename(path_or_bytes)
    if len(data) < 6 or data[2] != 0 or data[3] != 10: raise ValueError("not an STDF file (no FAR record first)")
    end = ">" if data[4] == 1 else "<"           # FAR.CPU_TYPE: 1 = big-endian (Sun), 2 = little-endian (PC)
    if data[5] != 4: raise ValueError("STDF version %d; only V4 is supported" % data[5])
    p, mir, out, cur = 0, {}, [], None
    while p + 4 <= len(data):
        ln = struct.unpack(end + "H", data[p:p + 2])[0]; typ, sub = data[p + 2], data[p + 3]
        body = data[p + 4:p + 4 + ln]; p += 4 + ln; r = _Rd(body, end)
        if (typ, sub) == (1, 10):                                     # MIR
            setup_t, start_t = r.U4(), r.U4(); r.U1(); r.C1(); r.C1(); r.C1(); r.U2(); r.C1()
            lot, part_typ, node, tstr = r.Cn(), r.Cn(), r.Cn(), r.Cn()
            mir = {"lot": lot, "product": part_typ, "tester": node or tstr, "start_time": _ts(start_t)}
        elif (typ, sub) == (2, 10):                                   # WIR
            r.U1(); r.U1(); t = r.U4(); cur = {"wafer": r.Cn(), "start_time": _ts(t), "x": [], "y": [], "fail": [], "hb": [], "sb": []}
        elif (typ, sub) == (5, 20) and cur is not None:               # PRR
            r.U1(); r.U1(); flg = r.U1(); r.U2(); hb, sb, x, y = r.U2(), r.U2(), r.I2(), r.I2()
            if flg is None or x is None or y is None or x == -32768 or y == -32768: continue
            if good_bins is not None: fail = hb not in good_bins
            elif flg & 0x10: fail = hb != 1                           # bit 4: pass/fail flag not valid -> hard bin 1 = pass
            else: fail = bool(flg & 0x08)                             # bit 3: part failed
            cur["x"].append(x); cur["y"].append(y); cur["fail"].append(fail); cur["hb"].append(hb); cur["sb"].append(sb)
        elif (typ, sub) == (2, 20) and cur is not None:               # WRR
            r.U1(); r.U1(); r.U4(); [r.U4() for _ in range(5)]; wid = r.Cn()
            if cur["x"]:
                m, b, x0, y0 = _grid(cur["x"], cur["y"], cur["fail"], cur["hb"])
                sb = _grid(cur["x"], cur["y"], cur["fail"], cur["sb"])[1]
                meta = dict(mir, wafer=cur["wafer"] or wid, source=src, x0=x0, y0=y0, bin_kind="hard_bin")
                if cur["start_time"]: meta["start_time"] = cur["start_time"]
                w = Wafer(m, b, meta); w.soft_bins = sb; out.append(w)
            cur = None
    if cur is not None and cur["x"]:
        msg = "the file ends in the middle of wafer %s" % (cur["wafer"] or len(out) + 1)
        if not out: raise ValueError(msg)
        warnings.warn(msg + ", so that wafer was left out")
    return out


def write_stdf(path, wafers, lot="LOT", product="PRODUCT", tester="TESTER", t0=1797500000):
    """Minimal valid STDF V4 (little-endian) for tests and demos: FAR, MIR, then WIR/PIR/PRR../WRR per wafer, MRR.
    wafers: list of (wafer_id, map) or (wafer_id, map, hard_bins)."""
    def rec(typ, sub, body): return struct.pack("<HBB", len(body), typ, sub) + body
    def cn(s): s = s.encode("latin-1")[:255]; return bytes([len(s)]) + s
    out = rec(0, 10, bytes([2, 4]))
    mir = struct.pack("<IIBcccHc", t0, t0, 1, b"P", b" ", b" ", 0, b" ") + cn(lot) + cn(product) + cn(tester) + cn("") + cn("triage-demo") + b"\x00" * 25
    out += rec(1, 10, mir)
    for k, w in enumerate(wafers):
        wid, m = w[0], np.asarray(w[1]); hb = np.asarray(w[2]) if len(w) > 2 else np.where(m == 2, 5, 1)
        t = t0 + 3600 * k; out += rec(2, 10, struct.pack("<BBI", 1, 255, t) + cn(wid)); n = good = 0
        for y, x in zip(*np.nonzero(m)):
            fail = m[y, x] == 2; n += 1; good += not fail
            out += rec(5, 10, struct.pack("<BB", 1, 1))
            out += rec(5, 20, struct.pack("<BBBHHHhhI", 1, 1, 0x08 if fail else 0, 1, int(hb[y, x]), int(hb[y, x]), int(x), int(y), 10) + cn("") + cn("") + b"\x00")
        out += rec(2, 20, struct.pack("<BBIIIIII", 1, 255, t + 600, n, 0, 0, good, 0) + cn(wid) + cn("") + cn("") + cn("") + cn("") + cn(""))
    out += rec(1, 20, struct.pack("<Ic", t0 + 99999, b" ") + cn("") + cn(""))
    open(path, "wb").write(out)


# ---------------------------------------------------------------- SEMI E142
def _local(tag): return tag.rsplit("}", 1)[-1]


def _find_all(el, name): return [e for e in el.iter() if _local(e.tag) == name]


def read_e142(path_or_bytes):
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    if b"<!DOCTYPE" in data[:2000] or b"<!ENTITY" in data: raise ValueError("DTDs and entities are not accepted in E142 input")
    try: root = ET.fromstring(data)
    except ET.ParseError as e: raise ValueError("not complete XML (%s)" % e) from None
    src = "e142" if isinstance(path_or_bytes, (bytes, bytearray)) else os.path.basename(path_or_bytes)
    layouts = {}
    for L in _find_all(root, "Layout"):
        d = next((c for c in L if _local(c.tag) == "Dimension"), None)
        if d is not None: layouts[L.get("LayoutId")] = (int(d.get("X")), int(d.get("Y")))
    lots = {s.get("SubstrateId"): s.get("LotId") for s in _find_all(root, "Substrate")}
    out = []
    for sm in _find_all(root, "SubstrateMap"):
        sid = sm.get("SubstrateId"); dims = layouts.get(sm.get("LayoutSpecifier"))
        for ov in [o for o in sm if _local(o.tag) == "Overlay"][:1]:      # first overlay = the test bin map
            bcm = next((c for c in ov.iter() if _local(c.tag) == "BinCodeMap"), None)
            if bcm is None: continue
            btype, null = bcm.get("BinType", "Integer2"), bcm.get("NullBin", "")
            good = {d.get("BinCode") for d in _find_all(bcm, "BinDefinition") if (d.get("BinQuality") or "").lower() in GOOD_WORDS}
            codes = [c for c in bcm if _local(c.tag) == "BinCode"]
            xs, ys, vals = [], [], []
            if codes and codes[0].get("X") is not None:
                for c in codes: xs.append(int(c.get("X"))); ys.append(int(c.get("Y"))); vals.append((c.text or "").strip())
            else:
                w = {"HexaDecimal": 2, "Decimal": 3, "ASCII": 1}.get(btype, 0)
                for yy, c in enumerate(codes):
                    row = (c.text or "").strip(); toks = row.split() if not w else [row[i:i + w] for i in range(0, len(row), w)]
                    for xx, t in enumerate(toks): xs.append(xx); ys.append(yy); vals.append(t)
            keep = [i for i, v in enumerate(vals) if v != null and v != ""]
            if not keep: continue
            def as_int(v):
                try: return int(v, 16) if btype == "HexaDecimal" else int(v)
                except ValueError: return ord(v[0])
            if not good: good = {"1", "01", "001"}
            fail = [vals[i] not in good and str(as_int(vals[i])) not in {str(as_int(g)) for g in good} for i in keep]
            m, b, x0, y0 = _grid([xs[i] for i in keep], [ys[i] for i in keep], fail, [as_int(vals[i]) for i in keep])
            if dims: _check_size(dims[1], dims[0])
            if dims and m.shape != (dims[1], dims[0]) and x0 == 0 and y0 == 0:
                mm = np.zeros((dims[1], dims[0]), np.uint8); bb = np.full(mm.shape, -1, np.int32)
                h, w_ = min(m.shape[0], dims[1]), min(m.shape[1], dims[0]); mm[:h, :w_], bb[:h, :w_] = m[:h, :w_], b[:h, :w_]; m, b = mm, bb
            out.append(Wafer(m, b, {"lot": lots.get(sid) or sm.get("LotId") or "", "wafer": sid, "product": "", "tester": "",
                                    "source": src, "x0": x0, "y0": y0, "bin_kind": "bin_code"}))
    return out


def write_e142(path, wafer, result=None):
    """E142-style MapData with the original bin map as the first Overlay and, if a triage result is given, a second
    Overlay 'WaferTriage' whose BinDefinitions state the call (pass/fail per die, call and types in BinDescription)."""
    m, b = wafer.map, wafer.bins; H, W = m.shape; sid = str(wafer.meta.get("wafer") or "W1")
    root = ET.Element("MapData"); ls = ET.SubElement(root, "Layouts")
    L = ET.SubElement(ls, "Layout", LayoutId="Die", DefaultUnits="mm", TopLevel="True"); ET.SubElement(L, "Dimension", X=str(W), Y=str(H))
    ET.SubElement(ET.SubElement(root, "Substrates"), "Substrate", SubstrateType="Wafer", SubstrateId=sid, LotId=str(wafer.meta.get("lot") or ""))
    sm = ET.SubElement(ET.SubElement(root, "SubstrateMaps"), "SubstrateMap", SubstrateType="Wafer", SubstrateId=sid, LayoutSpecifier="Die",
                       OriginLocation="UpperLeft", AxisDirection="DownRight")
    ov = ET.SubElement(sm, "Overlay", MapName="TestBins", MapVersion="1")
    bcm = ET.SubElement(ov, "BinCodeMap", BinType="Integer2", NullBin="-1")
    bd = ET.SubElement(bcm, "BinDefinitions")
    for code in sorted(set(b[m > 0].tolist())):
        q = "Good" if (m[b == code] == 1).all() else "Fail"
        ET.SubElement(bd, "BinDefinition", BinCode=str(code), BinCount=str(int((b == code).sum())), BinQuality=q)
    for y, x in zip(*np.nonzero(m)): ET.SubElement(bcm, "BinCode", X=str(x), Y=str(y)).text = str(int(b[y, x]))
    if result is not None:
        ov2 = ET.SubElement(sm, "Overlay", MapName="WaferTriage", MapVersion="1")
        bcm2 = ET.SubElement(ov2, "BinCodeMap", BinType="Integer2", NullBin="0"); bd2 = ET.SubElement(bcm2, "BinDefinitions")
        desc = "call=%s; types=%s; reason=%s" % (result.get("predicted"), result.get("defect_types", ""), result.get("reason", ""))
        ET.SubElement(bd2, "BinDefinition", BinCode="1", BinQuality="Good", BinDescription="passing die")
        ET.SubElement(bd2, "BinDefinition", BinCode="2", BinQuality="Fail", BinDescription="failing die; wafer " + desc)
        for y, x in zip(*np.nonzero(m)): ET.SubElement(bcm2, "BinCode", X=str(x), Y=str(y)).text = str(int(m[y, x]))
    ET.indent(root); ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


# ---------------------------------------------------------------- CSV die list
PASS_WORDS = {"1", "true", "t", "p", "pass", "passed", "y", "yes", "good", "ok"}
FAIL_WORDS = {"0", "false", "f", "fail", "failed", "n", "no", "bad"}


def _number(row, col, line):
    try: return int(float(row[col]))
    except (ValueError, OverflowError): raise ValueError("line %d: %s is %r, not a number" % (line, col, row[col])) from None


def _passed(row, line):
    v = row["pass"].lower(); v = v[:-2] if v in ("1.0", "0.0") else v
    if v in PASS_WORDS: return True
    if v in FAIL_WORDS: return False
    raise ValueError("line %d: pass is %r; use 1/0, true/false, P/F or pass/fail" % (line, row["pass"]))


def read_csv(path_or_text, good_bins=(1,)):
    is_text = "\n" in str(path_or_text)
    data = path_or_text if is_text else open(path_or_text, "rb").read()
    src = "csv" if is_text else os.path.basename(path_or_text)
    cols, rows = read_rows(data); cols = set(cols)
    if not cols: return []
    if not {"x", "y"} <= cols or not {"pass", "bin"} & cols: raise ValueError("CSV needs columns x, y and pass or bin")
    groups = {}
    for ln, r in rows: groups.setdefault((r.get("lot", ""), r.get("wafer", "")), []).append((ln, r))
    out = []
    for (lot, wid), rs in groups.items():
        xs = [_number(r, "x", ln) for ln, r in rs]; ys = [_number(r, "y", ln) for ln, r in rs]
        if "bin" in cols:
            bins = [_number(r, "bin", ln) for ln, r in rs]; fail = [b not in good_bins for b in bins]
        else:
            fail = [not _passed(r, ln) for ln, r in rs]; bins = [0 if f else 1 for f in fail]
        m, b, x0, y0 = _grid(xs, ys, fail, bins); r0 = rs[0][1]
        meta = {"lot": lot, "wafer": wid, "product": r0.get("product", ""), "tester": r0.get("tester", ""), "start_time": r0.get("time"),
                "source": src, "x0": x0, "y0": y0, "bin_kind": "bin" if "bin" in cols else "pass_fail"}
        out.append(Wafer(m, b, meta))
    return out


# ---------------------------------------------------------------- .npz maps
def check_map(m):
    """A 2-D array of 0 = no die, 1 = pass, 2 = fail as uint8, or a ValueError that says what is wrong with it."""
    m = np.asarray(m)
    if m.ndim != 2: raise ValueError("has %d dimension%s, a wafer map has 2" % (m.ndim, "" if m.ndim == 1 else "s"))
    if m.dtype.kind not in "iuf": raise ValueError("holds %s, not the numbers 0, 1 and 2" % ("true/false values" if m.dtype.kind == "b" else "text"))
    if not np.isin(m, (0, 1, 2)).all(): raise ValueError("has values other than 0 = no die, 1 = pass, 2 = fail")
    if not m.any(): raise ValueError("has no dies")
    _check_size(*m.shape)
    return m.astype(np.uint8)


def read_npz(src):
    """.npz (path or file object) -> ({name: map}, [one sentence per array that is not a wafer map])."""
    try: z = np.load(src, allow_pickle=False)
    except (ValueError, OSError, EOFError, zipfile.BadZipFile): z = None
    if not isinstance(z, np.lib.npyio.NpzFile): raise ValueError("not a .npz file")
    maps, bad = {}, []
    with z:
        for k in z.files:
            try: maps[k] = check_map(z[k])
            except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as e:
                bad.append("array '%s' %s" % (k, "holds Python objects, not a map" if "allow_pickle" in str(e) else e))
    if not maps and not bad: raise ValueError("the file holds no arrays")
    return maps, bad


def read_any(path, good_bins=None):
    """Pick the reader from the file's content (STDF FAR header, XML, or CSV text)."""
    head = open(path, "rb").read(64)
    if len(head) >= 4 and head[2] == 0 and head[3] == 10: return read_stdf(path, good_bins)
    if head.lstrip().startswith(b"<"): return read_e142(path)
    if head.startswith(b"PK") or path.lower().endswith(".npz"):
        out = []; maps, bad = read_npz(path)
        if bad and not maps: raise ValueError(bad[0])
        for b in bad: warnings.warn(b + ", so it was left out")
        for k, m in maps.items():
            lot, wid = k.split("__", 1) if "__" in k else ("", k)
            out.append(Wafer(m, np.where(m == 2, 0, np.where(m == 1, 1, -1)).astype(np.int32), {"lot": lot, "wafer": wid, "product": "", "tester": "", "source": os.path.basename(path), "bin_kind": "pass_fail"}))
        return out
    return read_csv(path, tuple(good_bins) if good_bins else (1,))


def read_upload(name, data):
    """A file dropped on a page (name, bytes) -> (wafers, notes about parts left out). ValueError when nothing can be read."""
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always"); p = os.path.join(d, os.path.basename(name)); open(p, "wb").write(data)
        try: got = read_any(p)
        except (TypeError, KeyError, IndexError, struct.error) as e: raise ValueError("not laid out as expected (%s)" % e) from None
    if not got: raise ValueError("no wafer maps found in it")
    return got, [str(w.message) for w in said if w.category is UserWarning]
