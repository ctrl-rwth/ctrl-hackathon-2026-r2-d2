"""
STEP 6a - TEACH: show the robot ONE crossing (optionally a second one). No tool / TCP needed.

    python step6_teach.py --fwd 5 --right 5
    python step6_teach.py --fwd 5 --right 5 --fwd2 9 --right2 5      # + second crossing -> cage angle

Crossing numbering (as seen from the robot):
  --fwd   N : the N-th cross bar counted going AWAY from the robot  (1 = closest to the robot)
  --right N : the N-th long bar counted from the robot's RIGHT side (1 = right-most)

1. STOP the program. Jog (any tool, any mode) until the WIRE TIP sits on that crossing, torch held
   the way you want it for ALL crossings. START the program. Press Enter.
2. (optional) STOP. Jog in LINEAR mode ONLY (do not rotate!) to the second crossing. START. Enter.
Saves taught.json for step6_run.py.
"""
import argparse
import json

import numpy as np

from abb_client import AbbClient, load_crossings, mat_to_quat, quat_to_mat

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="192.168.125.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--fwd", type=int, required=True)
ap.add_argument("--right", type=int, required=True)
ap.add_argument("--fwd2", type=int, default=0)
ap.add_argument("--right2", type=int, default=0)
args = ap.parse_args()

top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]


def crossing(fwd, right):
    c = min(top, key=lambda c: np.hypot(c["x"] - 100 * fwd, c["y"] - 100 * right))
    return c, np.array([c["x"], c["y"], c["z"] + 12.0])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


rob = AbbClient(args.ip, args.port, timeout=900)
print("ping:", rob.ping())
print("cage frame = robot base while teaching:", rob.set_cage((0, 0, 0), (1, 0, 0, 0)))

cA, pA = crossing(args.fwd, args.right)
input(f"\nA: wire tip on crossing fwd {args.fwd}, right {args.right} (crossing {int(cA['id'])}), "
      f"program running -> Enter ")
FA, qA = rob.flange_in_cage()
RA = quat_to_mat(qA)
print(f"   flange at {np.round(FA, 1)}  quat {np.round(qA, 5)}")

yaw = 0.0
scale, along_fwd = 1.0, True
if args.fwd2 and args.right2:
    cB, pB = crossing(args.fwd2, args.right2)
    input(f"\nB: LINEAR jog only (no rotation!) to crossing fwd {args.fwd2}, right {args.right2} "
          f"(crossing {int(cB['id'])}), program running -> Enter ")
    FB, qB = rob.flange_in_cage()
    rot = np.degrees(np.arccos(np.clip((np.trace(RA.T @ quat_to_mat(qB)) - 1) / 2, -1, 1)))
    dm, dc = (FB - FA)[:2], (pB - pA)[:2]
    yaw = np.arctan2(dm[1], dm[0]) - np.arctan2(dc[1], dc[0])
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    print(f"   flange at {np.round(FB, 1)}   (orientation changed by {rot:.1f} deg - should be ~0)")
    print(f"   measured distance {np.linalg.norm(dm):.0f} mm vs drawing {np.linalg.norm(dc):.0f} mm "
          f"(big difference = wrong crossing counted)")
    print(f"   cage is turned {np.degrees(yaw):.2f} deg relative to the robot; height difference "
          f"{FB[2] - FA[2]:.1f} mm")
    scale = np.linalg.norm(dm) / np.linalg.norm(dc)
    along_fwd = abs(dc[0]) >= abs(dc[1])
    print(f"   real spacing / drawing spacing along {'fwd' if along_fwd else 'right'}: {scale:.4f}")

R = Rz(yaw)
tipA = FA + RA @ np.array([-24.8862, 1.59206, 361.144])  # tool_tGun tip, used for the safety checks
o = tipA - R @ pA                                      # cage corner in robot base
d = R.T @ (FA - o) - pA                                # flange offset from crossing, cage frame
q_fc = mat_to_quat(R.T @ RA)                           # flange orientation in cage frame
json.dump({"cage_pos": o.tolist(), "cage_quat": mat_to_quat(R).tolist(), "offset": d.tolist(),
           "flange_quat": q_fc.tolist(), "start_id": int(cA["id"]), "yaw_deg": float(np.degrees(yaw)),
           "scale_fwd": float(scale) if along_fwd else 1.0, "scale_right": 1.0 if along_fwd else float(scale)},
          open("taught.json", "w"), indent=1)
print(f"\nsaved taught.json  (cage corner approx. {np.round(o, 0)}, yaw {np.degrees(yaw):.2f} deg)")
rob.close()
