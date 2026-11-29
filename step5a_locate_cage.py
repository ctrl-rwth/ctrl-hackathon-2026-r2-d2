"""
STEP 5a - REAL ROBOT: find where the cage is, by touching 3 crossings with the torch tip.

    python step5a_locate_cage.py --ip 192.168.125.1

For each of the 3 crossings the script asks for:
  1. STOP the RAPID program (FlexPendant), hand-guide (lead-through) the torch so the WIRE TIP
     touches the TOP of the crossing, right in the middle where the two bars cross.
  2. START the program again (it continues waiting for Python), press Enter here.
     (Or type the X Y Z from the FlexPendant jog window, tool tTorch, wobj0.)
Crossings are given as (col, row): col 0..16 along the long side X, row 0..10 along Y,
counted from the cage corner = PXML origin (the corner of the drawing ST1000).
Writes cage_frame.json and sends the frame to the robot.
"""
import argparse
import json

import numpy as np

from abb_client import AbbClient, load_crossings, mat_to_quat

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="192.168.125.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--points", default="0,0 4,0 0,4", help='crossings to touch as "col,row col,row col,row"')
args = ap.parse_args()

top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]


def crossing_at(col, row):
    want = np.array([100 + 100 * col, 100 + 100 * row])
    return min(top, key=lambda c: np.hypot(c["x"] - want[0], c["y"] - want[1]))


rob = AbbClient(args.ip, args.port, timeout=600)
print("ping:", rob.ping())

cad, meas = [], []
for k, pr in enumerate(args.points.split()):
    col, row = map(int, pr.split(","))
    c = crossing_at(col, row)
    p_cad = np.array([c["x"], c["y"], c["z"] + 12.0])          # top surface of the upper bar
    print(f"\nPOINT {k + 1}: crossing col {col}, row {row}  (CAD x={p_cad[0]:.0f} y={p_cad[1]:.0f})")
    print("   counted from the cage corner that is the drawing origin; col along the LONG side")
    s = input("   touch it with the wire tip, restart the program, press Enter (or type X Y Z): ").strip()
    if s:
        p = np.array([float(v) for v in s.replace(",", " ").split()[:3]])
    else:
        p = np.array(rob.tip_in_base())
    print(f"   robot says tip at {np.round(p, 1)}")
    cad.append(p_cad)
    meas.append(p)

# best rigid transform  meas = R @ cad + t   (Kabsch)
A, B = np.array(cad), np.array(meas)
ca, cb = A.mean(0), B.mean(0)
U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
R = Vt.T @ D @ U.T
t = cb - R @ ca
res = np.linalg.norm((A @ R.T + t) - B, axis=1)
q = mat_to_quat(R)
tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))

print(f"\ncage frame in robot base:  pos {np.round(t, 1)}  quat {np.round(q, 5)}")
print(f"cage rotated {yaw:.1f} deg around Z, tilted {tilt:.1f} deg")
print(f"fit error per point: {np.round(res, 1)} mm   (good: all below ~3 mm)")
if res.max() > 5:
    print("!! large error: wrong crossing touched, or the torch TCP is not calibrated")
if tilt > 3:
    print("!! cage looks tilted > 3 deg - check the points (or the cage really is not level)")

json.dump({"pos": t.tolist(), "quat": q.tolist(), "points_cad": A.tolist(), "points_robot": B.tolist(),
           "residual_mm": res.tolist()}, open("cage_frame.json", "w"), indent=1)
print("set cage:", rob.set_cage(t, q))
print("saved cage_frame.json")
rob.close()
