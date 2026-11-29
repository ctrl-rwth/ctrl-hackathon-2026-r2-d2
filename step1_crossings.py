"""
STEP 1 - Parse a STRAKON / Progress PXML rebar file and compute every bar crossing.

Usage:
    python step1_crossings.py ST1000.pxml            # writes crossings.csv + crossings_plot.png
    python step1_crossings.py ST1000.pxml --stl ST1000_bars_mm.stl   # also checks against the STL

Coordinates are in mm, in the CAD (cage) frame from the PXML.
"""
import argparse
import csv
import math
import xml.etree.ElementTree as ET

import numpy as np

NS = {"p": "http://progress-m.com/ProgressXML/Version1"}


def rot_x(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def bar_polyline(bar):
    """Return the centreline corner points of one bar (bends treated as sharp corners).

    PXML convention used here (verified against the STL):
      - start point X,Y,Z, local frame = world frame rotated by RotZ
      - each segment: rotate frame about local x by RotX, then bend about local y by -BendY,
        then walk L along local x
      - 'SegmentsHaveOuterLen': L is measured to the outer bar surface, so the centreline
        length is L minus d/2 for every bent end of that segment.
    """
    d = float(bar.find("p:Diameter", NS).text)
    p = np.array([float(bar.find(f"p:{k}", NS).text) for k in "XYZ"])
    R = rot_z(float(bar.find("p:RotZ", NS).text))
    segs = bar.findall("p:Segment", NS)
    pts = [p.copy()]
    n = len(segs)
    for i, s in enumerate(segs):
        rx = float(s.find("p:RotX", NS).text)
        by = float(s.find("p:BendY", NS).text)
        L = float(s.find("p:L", NS).text)
        R = R @ rot_x(rx) @ rot_y(-by)
        bent_ends = (1 if i > 0 else 0) + (1 if i < n - 1 else 0)
        Lc = L - bent_ends * d / 2.0
        p = p + R[:, 0] * Lc
        pts.append(p.copy())
    return np.array(pts), d


def load_bars(path):
    root = ET.parse(path).getroot()
    bars = []
    for b in root.iter(f"{{{NS['p']}}}Bar"):
        pts, d = bar_polyline(b)
        bars.append({
            "id": b.get("GlobalID"),
            "pos": int(b.find("p:Pos", NS).text),
            "d": d,
            "pts": pts,
        })
    return bars


def seg_seg_closest(p1, q1, p2, q2):
    """Closest points between segments p1-q1 and p2-q2. Returns (s, t, c1, c2)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-9 else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return s, t, p1 + d1 * s, p2 + d2 * t


def find_crossings(bars, contact_tol=4.0, end_margin=25.0):
    """A crossing = two non-parallel straight segments of different bars whose centrelines
    pass within (d1+d2)/2 +- contact_tol of each other, away from the segment ends (bends)."""
    out = []
    for i in range(len(bars)):
        for j in range(i + 1, len(bars)):
            A, B = bars[i], bars[j]
            touch = (A["d"] + B["d"]) / 2
            for a0, a1 in zip(A["pts"][:-1], A["pts"][1:]):
                la = np.linalg.norm(a1 - a0)
                ua = (a1 - a0) / la
                for b0, b1 in zip(B["pts"][:-1], B["pts"][1:]):
                    lb = np.linalg.norm(b1 - b0)
                    ub = (b1 - b0) / lb
                    if abs(ua @ ub) > 0.95:          # parallel -> lap, not a crossing
                        continue
                    s, t, ca, cb = seg_seg_closest(a0, a1, b0, b1)
                    dist = np.linalg.norm(ca - cb)
                    if abs(dist - touch) > contact_tol:
                        continue
                    if not (end_margin < s * la < la - end_margin and end_margin < t * lb < lb - end_margin):
                        continue
                    centre = (ca + cb) / 2          # contact point between the two bars
                    normal = np.cross(ua, ub)
                    normal /= np.linalg.norm(normal)
                    if normal[2] < 0:               # point the normal "up"/outwards in +Z if possible
                        normal = -normal
                    out.append({
                        "bar_a": A["id"], "pos_a": A["pos"], "bar_b": B["id"], "pos_b": B["pos"],
                        "x": centre[0], "y": centre[1], "z": centre[2],
                        "dir_a": ua, "dir_b": ub, "normal": normal,
                    })
    # label layer from the contact normal + height
    zs = np.array([c["z"] for c in out])
    zmid = (zs.min() + zs.max()) / 2 if len(zs) else 0
    for k, c in enumerate(out):
        c["id"] = k
        if abs(c["normal"][2]) > 0.9:
            c["layer"] = "top" if c["z"] > zmid else "bottom"
        else:
            c["layer"] = "side"
    return out


def dedupe(crossings, tol=10.0):
    """Hook laps lie on top of a straight leg, so the same physical crossing is found twice."""
    keep = []
    for c in crossings:
        p = np.array([c["x"], c["y"], c["z"]])
        if all(np.linalg.norm(p - np.array([k["x"], k["y"], k["z"]])) > tol for k in keep):
            keep.append(c)
    for k, c in enumerate(keep):
        c["id"] = k
    return keep


def _bar_centre_in_slice(mesh, origin, normal, near, search=15.0):
    """Slice the mesh with a plane and return the centre of the bar cross-section closest to `near`."""
    sec = mesh.section(plane_origin=origin, plane_normal=normal)
    if sec is None:
        return None
    best, bd = None, search
    for loop in sec.discrete:
        c = loop.mean(0)
        r = np.linalg.norm(loop - c, axis=1).mean()
        if r > 9:                     # merged blob (two touching bars) -> skip
            continue
        dist = np.linalg.norm(c - near)
        if dist < bd:
            best, bd = c, dist
    return best


def snap_to_stl(crossings, stl_path, offset=30.0):
    """Move every crossing onto the real bar centres of the 'realistic' STL.
    For each bar we cut the STL perpendicular to it, 30 mm either side of the crossing,
    and average the two bar-section centres."""
    import trimesh
    mesh = trimesh.load(stl_path)
    moved = []
    for c in crossings:
        p = np.array([c["x"], c["y"], c["z"]])
        centres = []
        for u in (c["dir_a"], c["dir_b"]):
            cs = []
            for sgn in (-1, 1):
                q = p + sgn * offset * u
                cc = _bar_centre_in_slice(mesh, q, u, q)
                if cc is not None:
                    cs.append(cc)
            centres.append((np.mean(cs, axis=0), u) if cs else None)
        if None in centres:
            c["snapped"] = False
            continue
        (ca, ua), (cb, ub) = centres
        # closest points of the two real centrelines, crossing point = midpoint (contact point)
        _, _, pa, pb = seg_seg_closest(ca - 500 * ua, ca + 500 * ua, cb - 500 * ub, cb + 500 * ub)
        new = (pa + pb) / 2
        moved.append(np.linalg.norm(new - p))
        c["x"], c["y"], c["z"] = new
        c["snapped"] = True
    m = np.array(moved)
    print(f"snapped {len(m)}/{len(crossings)} crossings to STL: shift mean {m.mean():.1f} mm, max {m.max():.1f} mm")
    return crossings


def save_csv(crossings, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "layer", "x", "y", "z", "nx", "ny", "nz",
                    "ax", "ay", "az", "bx", "by", "bz", "pos_a", "pos_b", "bar_a", "bar_b"])
        for c in crossings:
            w.writerow([c["id"], c["layer"], *np.round([c["x"], c["y"], c["z"]], 2),
                        *np.round(c["normal"], 4), *np.round(c["dir_a"], 4), *np.round(c["dir_b"], 4),
                        c["pos_a"], c["pos_b"], c["bar_a"], c["bar_b"]])


def plot(bars, crossings, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")
    for b in bars:
        ax.plot(*b["pts"].T, color="tab:blue" if b["pos"] == 1 else "tab:orange", lw=1)
    colors = {"top": "red", "bottom": "green", "side": "purple"}
    for layer, col in colors.items():
        P = np.array([[c["x"], c["y"], c["z"]] for c in crossings if c["layer"] == layer])
        if len(P):
            ax.scatter(*P.T, s=8, c=col, label=f"{layer} ({len(P)})")
    ax.set_xlabel("X mm"); ax.set_ylabel("Y mm"); ax.set_zlabel("Z mm")
    ax.set_box_aspect((1800, 1200, 400))
    ax.legend()
    ax.set_title(f"ST1000 - {len(crossings)} crossings")
    plt.tight_layout()
    plt.savefig(path, dpi=130)


def check_against_stl(bars, stl_path):
    import trimesh
    m = trimesh.load(stl_path)
    P = np.vstack([b["pts"] for b in bars])
    r = max(b["d"] for b in bars) / 2
    print(f"STL bounds        min {m.bounds[0]}  max {m.bounds[1]}")
    print(f"PXML centreline   min {P.min(0) - r}  max {P.max(0) + r}   (+/- bar radius)")
    ok = np.allclose(m.bounds, [P.min(0) - r, P.max(0) + r], atol=1.0)
    print("bounding box check:", "OK" if ok else "MISMATCH - check PXML convention")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pxml")
    ap.add_argument("--stl")
    ap.add_argument("--csv", default="crossings.csv")
    ap.add_argument("--png", default="crossings_plot.png")
    args = ap.parse_args()

    bars = load_bars(args.pxml)
    print(f"bars: {len(bars)}  (pos counts: "
          f"{ {p: sum(b['pos'] == p for b in bars) for p in sorted({b['pos'] for b in bars})} })")
    if args.stl:
        check_against_stl(bars, args.stl)
    crossings = dedupe(find_crossings(bars))
    if args.stl:
        crossings = snap_to_stl(crossings, args.stl)
    layers = {l: sum(c["layer"] == l for c in crossings) for l in ("top", "bottom", "side")}
    print(f"crossings: {len(crossings)}  {layers}")
    save_csv(crossings, args.csv)
    plot(bars, crossings, args.png)
    print(f"wrote {args.csv} and {args.png}")
