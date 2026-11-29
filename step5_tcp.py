"""
STEP 5 (TCP) - calibrate the torch wire tip WITHOUT the FlexPendant menu (4+ point method).

    python step5_tcp.py --ip 192.168.125.1 --points 5

Put a sharp fixed point (nail / screw tip) on the table within reach. For each point:
  1. STOP the RAPID program on the pendant
  2. lead-through: put the WIRE TIP exactly on the nail tip, each time from a CLEARLY DIFFERENT angle
     (tilt the torch 30-45 deg left / right / forward / back / rotated)
  3. START the program again, press Enter here
Prints the TCP (x, y, z in the flange frame) and the error. Copy the printed tooldata line into
RebarServer (line "PERS tooldata tTorch := ...") -> Apply.
"""
import argparse

import numpy as np

from abb_client import AbbClient, quat_to_mat

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="192.168.125.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--points", type=int, default=5)
args = ap.parse_args()

rob = AbbClient(args.ip, args.port, timeout=600)
print("ping:", rob.ping())
print("cage frame = robot base for this calibration:", rob.set_cage((0, 0, 0), (1, 0, 0, 0)))

Rs, ts = [], []
for k in range(args.points):
    input(f"\npoint {k + 1}/{args.points}: wire tip on the nail tip (new angle!), program running -> Enter ")
    t, q = rob.flange_in_cage()
    Rs.append(quat_to_mat(q))
    ts.append(t)
    print(f"   flange at {np.round(t, 1)}")

# R_i p + t_i = P  for all i  ->  [R_i  -I] [p; P] = -t_i
A = np.vstack([np.hstack([R, -np.eye(3)]) for R in Rs])
b = np.concatenate([-t for t in ts])
x, *_ = np.linalg.lstsq(A, b, rcond=None)
p_tool, P_nail = x[:3], x[3:]
err = np.array([np.linalg.norm(R @ p_tool + t - P_nail) for R, t in zip(Rs, ts)])

angles = [np.degrees(np.arccos(np.clip((np.trace(Rs[0].T @ R) - 1) / 2, -1, 1))) for R in Rs[1:]]
print(f"\nTCP in flange frame: x={p_tool[0]:.1f}  y={p_tool[1]:.1f}  z={p_tool[2]:.1f} mm")
print(f"error per point: {np.round(err, 2)} mm   mean {err.mean():.2f} mm   (good: mean below ~1 mm)")
print(f"orientation spread vs point 1: {np.round(angles, 0)} deg (need > ~25 deg each for a good result)")
print("\nPut this into RebarServer (keeps the estimated nozzle direction):")
print(f"PERS tooldata tTorch := [TRUE,[[{p_tool[0]:.1f},{p_tool[1]:.1f},{p_tool[2]:.1f}],"
      f"[0.97630,0,-0.21644,0]],[2.0,[40,0,150],[1,0,0,0],0,0,0]];")
rob.close()
