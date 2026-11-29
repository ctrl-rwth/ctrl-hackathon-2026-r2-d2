"""
STEP 7a - TEACH THE CAMERA VIEW (once) + automatic pixel->mm calibration.

    python step7_teach_camera.py --fwd 5 --right 5

Needs taught.json (step6_teach). Camera on USB, RAPID program running.
1. A camera window opens. STOP the program, jog so crossing (fwd, right) is on the red X,
   camera looking down, distance ~100-150 mm (green). START the program. Click the window, press C.
2. The robot then moves the camera 10 mm forward and 10 mm sideways by itself and watches how the
   crossing moves in the image -> pixels per mm + directions. Saves camera_look.json.
"""
import argparse
import json

import cv2
import numpy as np

from abb_client import TGUN_POS, AbbClient, load_crossings, quat_to_mat
from cam import Camera
from vision import draw, find_crossing

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="192.168.125.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--fwd", type=int, required=True)
ap.add_argument("--right", type=int, required=True)
ap.add_argument("--step", type=float, default=10.0, help="calibration move, mm")
ap.add_argument("--clear", type=float, default=25.0,
                help="min. height of the torch tip above the cage top in the camera pose, mm")
args = ap.parse_args()

T = json.load(open("taught.json"))
top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]
c = min(top, key=lambda c: np.hypot(c["x"] - 100 * args.fwd, c["y"] - 100 * args.right))
p_cross = np.array([c["x"], c["y"], c["z"] + 12.0])

rob = AbbClient(args.ip, args.port, timeout=900)
print("ping:", rob.ping())
print("set cage:", rob.set_cage(T["cage_pos"], T["cage_quat"]))
print("camera tool = flange:", rob.set_cam_tool((0, 0, 0)))
cam = Camera()


def detect(n_try=5):
    for _ in range(n_try):
        color, depth = cam.grab(skip=3)
        r = find_crossing(depth)
        if r["ok"]:
            return r, color
    return r, color


print(f"put crossing fwd {args.fwd} / right {args.right} (id {int(c['id'])}) on the X, ~120 mm, "
      f"restart the program, then press C in the window")
while True:
    color, depth = cam.grab()
    r = find_crossing(depth)
    dist = cam.centre_depth(depth)
    v = draw(cam.draw_x(color), r, text=f"distance {dist} mm  {'crossing found' if r['ok'] else 'no crossing'}"
             f"   C = capture  Q = quit")
    cv2.imshow("teach camera view", v)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        raise SystemExit
    if k == ord("c"):
        break

F, q = rob.flange_in_cage()
# the torch hangs below the camera: in the look pose its tip must stay above the cage top
CAGE_TOP, TIP_CLEAR = 370.0, args.clear
tip_z = (F + quat_to_mat(np.array(q)) @ TGUN_POS)[2]
print(f"torch tip in this camera pose: {tip_z - CAGE_TOP:+.0f} mm relative to the cage top")
if tip_z < CAGE_TOP + TIP_CLEAR:
    raise SystemExit(f"NOT SAFE: the torch tip would be {CAGE_TOP + TIP_CLEAR - tip_z:.0f} mm too low at every crossing. "
                     f"Jog the robot {CAGE_TOP + TIP_CLEAR - tip_z:.0f} mm (or more) higher, or tilt the camera view, "
                     f"and teach again.")
r0, _ = detect()
if not r0["ok"]:
    raise SystemExit("crossing not detected at the taught pose - more light / closer (100-150 mm) and retry")
u0, v0 = r0["u"], r0["v"]
print(f"taught: flange {np.round(F, 1)}, crossing seen at pixel ({u0:.1f}, {v0:.1f})")

# automatic calibration: move the camera, see how the crossing moves in the image
J = np.zeros((2, 2))
for k, dxy in enumerate(([args.step, 0, 0], [0, args.step, 0])):
    res = rob.nudge(F + np.array(dxy), q)
    if res != "DONE":
        raise SystemExit(f"calibration move not possible ({res}) - teach at a crossing with more room")
    r, img = detect()
    if not r["ok"]:
        rob.nudge(F, q)
        raise SystemExit("crossing lost during calibration - more light / check the camera view")
    J[:, k] = [(r["u"] - u0) / args.step, (r["v"] - v0) / args.step]
    cv2.imshow("teach camera view", draw(img, r, (u0, v0), f"calibration move {k + 1}/2"))
    cv2.waitKey(500)
    rob.nudge(F, q)                                   # back to the taught pose before the next move
print(f"pixels per mm: moving +X -> ({J[0, 0]:.2f}, {J[1, 0]:.2f}) px,  moving +Y -> ({J[0, 1]:.2f}, {J[1, 1]:.2f}) px")
if abs(np.linalg.det(J)) < 0.5:
    raise SystemExit("calibration looks wrong (crossing hardly moved) - retry")

json.dump({"look_offset": (F - p_cross).tolist(), "look_quat": list(map(float, q)), "u0": u0, "v0": v0,
           "J": J.tolist(), "crossing": int(c["id"])}, open("camera_look.json", "w"), indent=1)
print("saved camera_look.json")
cam.close()
cv2.destroyAllWindows()
rob.close()
