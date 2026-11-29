"""
FIX CAMERA -> TORCH (direct measurement, 1 minute). Press Run in VS Code.

Measures where the torch must go for the crossing the camera sees - no crossing numbers involved:
  1  robot moves the camera above a crossing and centres it on the X by itself   (press C)
  2  you jog the WIRE TIP onto THAT SAME crossing (the one that was on the X)      (Enter)
  3  robot lifts, torch hovers 5 cm above that crossing                            (Y = right)
Updates camera_look.json (old one backed up). Needs taught.json + camera_look.json.
Every time it asks you to jog: STOP the program, jog, START the program, then answer here.
"""
import json
import os
import shutil
import time

import cv2
import numpy as np

from abb_client import TGUN_POS, AbbClient, load_crossings, quat_to_mat
from cam import Camera
from vision import draw, find_crossing

IP, PORT = "192.168.125.1", 1025
LOOK_FWD, LOOK_RIGHT = 4, 4          # crossing used for the measurement (any crossing inside the cage)

T = json.load(open("taught.json"))
CL = json.load(open("camera_look.json"))
look_off, look_q = np.array(CL["look_offset"]), np.array(CL["look_quat"])
J = np.array(CL["J"])
Jinv = np.linalg.inv(J)
u0, v0 = CL["u0"], CL["v0"]
PPM = float(np.linalg.svd(J, compute_uv=False)[0])
d_fl, q_fc = np.array(T["offset"]), np.array(T["flange_quat"])
sx, sy = T.get("scale_fwd", 1.0), T.get("scale_right", 1.0)

top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]
start = next(c for c in top if int(c["id"]) == T["start_id"])
c = min(top, key=lambda c: np.hypot(c["x"] - 100 * LOOK_FWD, c["y"] - 100 * LOOK_RIGHT))
p_nom = np.array([start["x"] + sx * (c["x"] - start["x"]), start["y"] + sy * (c["y"] - start["y"]), c["z"] + 12.0])

rob = AbbClient(IP, PORT, timeout=900)
print("calibrate camera->torch version 2")
print("ping:", rob.ping())
print("set cage:", rob.set_cage(T["cage_pos"], T["cage_quat"]))
print("camera tool = flange:", rob.set_cam_tool((0, 0, 0)))
cam = Camera()
WIN = "camera -> torch"

# ---------------------------------------------------------------- 1: camera centres a crossing
print(f"\n[1/3] camera goes above crossing fwd {LOOK_FWD} / right {LOOK_RIGHT} ...")
look0 = p_nom + look_off
res = rob.look(look0, look_q)
print("      robot:", res)
total = np.zeros(2)
for it in range(5):
    det = None
    for _ in range(4):
        color, depth = cam.grab_sharp()
        det = find_crossing(depth, expected=(u0, v0), radius=60 * PPM)
        if det["ok"]:
            break
    if not det["ok"]:
        print("      no crossing found near the X")
        break
    step = -Jinv @ np.array([det["u"] - u0, det["v"] - v0])
    print(f"      remaining {np.linalg.norm(step):.1f} mm")
    if np.linalg.norm(step) < 1.0:
        break
    total = total + step
    rob.nudge(look0 + np.array([total[0], total[1], 0.0]), look_q)

print("      camera window: a crossing should be on the red X (it does not matter which one).")
print("      C = OK, use it    J = I will jog the camera myself (STOP, jog, START, then C)    Q = quit")
while True:
    color, depth = cam.grab()
    det = find_crossing(depth, expected=(u0, v0), radius=60 * PPM)
    v = draw(cam.draw_x(color), det, (u0, v0), "crossing on the X?  C = yes   Q = quit")
    cv2.circle(v, (int(u0), int(v0)), 6, (0, 0, 255), 2)
    cv2.imshow(WIN, v)
    k = cv2.waitKey(30) & 0xFF
    if k == ord("q"):
        raise SystemExit("stopped")
    if k == ord("c"):
        break
F1, q1 = rob.flange_in_cage()
F1, q1 = np.array(F1), np.array(q1)
cv2.imwrite("camera_torch_view.png", v)

# ---------------------------------------------------------------- 2: wire tip onto THAT crossing
while True:
    input("\n[2/3] STOP program. Jog the WIRE TIP down onto the crossing that is on the X now (look at the\n"
          "      picture camera_torch_view.png if needed). Any orientation is fine. START program. Press Enter ")
    F2, q2 = rob.flange_in_cage()
    moved = float(np.linalg.norm(np.array(F2) - F1))
    if moved < 20:
        print(f"   !! the robot moved only {moved:.0f} mm since you pressed C - the wire tip is not on the crossing yet.\n"
              f"      (Did you START the program again after jogging?) Try again.")
        continue
    break
tip = np.array(F2) + quat_to_mat(np.array(q2)) @ TGUN_POS
new_off = F1 - tip
dxy = (new_off - look_off)[:2]
print(f"      camera pose vs crossing: old {np.round(look_off, 1)}  new {np.round(new_off, 1)}")
print(f"      difference {dxy[0]:+.0f} mm fwd, {dxy[1]:+.0f} mm left  (= {dxy[0] / 100:+.2f} / {dxy[1] / 100:+.2f} bars)")
tip_rel = (new_off + quat_to_mat(q1) @ TGUN_POS)[2]
if tip_rel < 15:
    raise SystemExit(f"!! in this camera pose the torch tip is only {tip_rel:+.0f} mm above the crossing - "
                     f"start again with the camera higher. Nothing saved.")

fn = "camera_look.json"
shutil.copy(fn, fn.replace(".json", f"_backup_{time.strftime('%Y%m%d_%H%M%S')}.json"))
CL.update({"look_offset": new_off.tolist(), "look_quat": q1.tolist(), "crossing": int(T["start_id"]),
           "tip_clear": float(tip_rel), "fixed_by": "fix_camera_torch.py"})
json.dump(CL, open(fn, "w"), indent=1)
os.utime(fn, None)
print("      saved camera_look.json")

# ---------------------------------------------------------------- 3: check
input("\n[3/3] STOP program, jog the torch UP ~10 cm (straight up), START program. Press Enter ")
res = rob.look(tip + d_fl + np.array([0, 0, 50.0]), q_fc)
print(f"      torch should now be 5 cm above the SAME crossing ({res})")
a = input("      Is it? (y/n) ").strip().lower()
res = rob.look(F1, q1)
cam.close()
cv2.destroyAllWindows()
rob.close()
if a.startswith("y"):
    print("\nOK. Now run_all.py with MODE = \"check\": camera and torch should be on the same crossing.")
else:
    print("\nNOT OK - paste the output to Claude.")
