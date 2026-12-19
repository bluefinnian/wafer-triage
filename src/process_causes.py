"""Which process steps to check first for each defect shape.

These are common rules of thumb from fab practice, not something the model learned: WM-811K has no process data.
A shape narrows the search to a few process areas; it cannot name a machine. Naming the machine needs the lots'
route history (which tool and chamber each lot went through at each step), see commonality.py.

Sources (rules of thumb, to confirm with the fab's own engineers):
  - Averroes, "Wafer Defect Map Analysis: How to Read Spatial Patterns & Find Root Causes"
    https://averroes.ai/blog/wafer-defect-map-analysis
  - Semiconductor Engineering, "Defect Challenges Grow At The Wafer Edge"
    https://semiengineering.com/defect-challenges-grow-at-the-wafer-edge
Standard library only, so it runs in the browser demo and the NumPy-only service."""
import re

# Process areas, and words that identify them in a route step name (lower case, matched as whole words or prefixes).
AREAS = {
    "Lithography": ["litho", "photo", "coat", "resist", "expose", "exposure", "scanner", "stepper", "develop", "track"],
    "Etch": ["etch", "rie", "plasma", "ash", "strip"],
    "Deposition": ["dep", "depo", "deposition", "cvd", "pvd", "ald", "epi", "sputter", "film", "metal"],
    "CMP": ["cmp", "polish", "planar"],
    "Wet clean": ["clean", "wet", "rinse", "scrub"],
    "Implant": ["implant", "imp", "ion"],
    "Thermal": ["anneal", "rtp", "furnace", "oxid", "diffusion", "thermal"],
    "Handling": ["handler", "sorter", "robot", "transfer", "load", "foup", "stocker"],
    "Test": ["probe", "test", "tester", "prober", "sort"],
}

# For each shape: the areas to check, most likely first, each with why and what to look at.
CAUSES = {
    "Center": [
        ("Lithography", "Resist dispense or spin problems in the coat/develop track leave the centre off.", "coat module dispense nozzle and spin recipe"),
        ("CMP", "Polish rate differs between centre and edge (pad wear, head pressure profile).", "CMP head pressure zones, pad life, centre-to-edge thickness"),
        ("Deposition", "Film thickness or temperature higher or lower at the centre of the chamber.", "chamber centre heater zone, film uniformity maps"),
    ],
    "Donut": [
        ("Lithography", "Resist redeposits in a ring during spin, or the spin speed profile is off.", "coat module spin profile and resist batch"),
        ("CMP", "A ring-shaped polish-rate band from the head's pressure zones.", "CMP head zone pressures, retaining ring"),
        ("Thermal", "A ring of uneven heating on the chuck or lamp array.", "RTP/anneal lamp zones, chuck temperature map"),
    ],
    "Edge-Ring": [
        ("Etch", "Plasma is less even at the wafer edge (focus/edge ring wear).", "etch chamber edge ring hours, edge etch-rate monitors"),
        ("Deposition", "Film thickness falls off at the edge.", "deposition chamber edge exclusion and uniformity"),
        ("Thermal", "Edge of the wafer runs hotter or colder.", "furnace/RTP edge temperature"),
    ],
    "Edge-Loc": [
        ("Handling", "Contact at one point on the edge from a robot blade, gripper or clamp.", "handler and gripper logs, wafer notch orientation"),
        ("Etch", "A local fault at one part of the chamber edge (clamp, lift pin, edge ring chip).", "etch chamber edge hardware, which side of the wafer"),
        ("Lithography", "Edge bead removal or exposure problem in one edge zone.", "edge bead removal settings, edge exposure"),
    ],
    "Loc": [
        ("Deposition", "A particle or flake fell in one spot from chamber walls or showerhead.", "chamber particle counts, time since last clean"),
        ("Lithography", "A local defocus from a chuck particle or a mask defect.", "scanner chuck cleanliness, reticle inspection"),
        ("Wet clean", "Residue or a drying mark in one area.", "wet bench drying step, chemical filters"),
    ],
    "Near-full": [
        ("Lithography", "A whole-wafer failure, often a wrong recipe, reticle or misprocessed layer.", "the lot's full process history and recipe IDs"),
        ("Implant", "Wrong dose or species on the whole wafer.", "implant recipe and dose logs"),
        ("Thermal", "Whole-wafer over- or under-heating.", "furnace/RTP logs for that run"),
    ],
    "Random": [
        ("Wet clean", "Scattered particles: the contamination baseline of the line.", "particle monitor wafers, clean bench filters"),
        ("Deposition", "Chamber flaking or gas-line particles spread over the wafer.", "chamber particle counts, time since last clean"),
        ("Handling", "Particles picked up in carriers or the load port.", "FOUP cleaning schedule, load port particles"),
    ],
    "Scratch": [
        ("CMP", "Slurry agglomerates or pad debris drag across the wafer during polish.", "CMP slurry filters, pad conditioner, post-CMP scratch counts"),
        ("Handling", "A robot blade or tweezers scrape the surface while moving the wafer.", "handler paths and robot calibration"),
        ("Wet clean", "Brush scrubbers drag a particle across the wafer.", "scrubber brush life"),
    ],
}

NOTE = ("Rules of thumb from fab practice, not learned from data: a shape narrows the search to a few process areas "
        "but cannot name the machine. Route history (which tool each lot ran on) is needed for that.")


def suggest(defect_types):
    """Process areas to check for one wafer's call, e.g. "Edge-Loc + Scratch" or ["Center"].
    Returns a list of {defect_type, area, why, check}, in the order the types were given."""
    if isinstance(defect_types, str): defect_types = [t.strip() for t in defect_types.split("+")]
    out = []
    for t in defect_types:
        for area, why, check in CAUSES.get(t, []):
            out.append({"defect_type": t, "area": area, "why": why, "check": check})
    return out


def areas_for(defect_type):
    return [a for a, _, _ in CAUSES.get(defect_type, [])]


def area_of_step(step):
    """Guess the process area from a route step's name ("CMP-M1", "Poly etch", "Probe"). None if no match."""
    words = re.findall(r"[a-z]+", str(step).lower())
    for area, keys in AREAS.items():
        if any(w == k or (len(k) >= 3 and w.startswith(k)) for w in words for k in keys): return area
    return None


def one_line(defect_type):
    """Short text for an alert: 'check CMP, Lithography or Handling first'."""
    a = areas_for(defect_type)
    if not a: return ""
    return "Usual places to check first: " + (", ".join(a[:-1]) + " or " + a[-1] if len(a) > 1 else a[0]) + "."
