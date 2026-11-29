"""
STEP 5b - REAL ROBOT: teach the camera view once.

    python step5b_camera_tool.py --ip 192.168.125.1 --cross 2,2

1. A camera window opens with the red X.
2. STOP the RAPID program, hand-guide the robot so crossing (col,row) sits EXACTLY on the X,
   camera looking straight down, distance ~120 mm (shown in the window, green = good).
3. START the program again, click the camera window, press C.
The script computes where the "look point" is relative to the flange (tCam), sends it to the robot
and saves camera_tool.json. From then on the robot can put ANY crossing on the X by itself.
Needs cage_frame.json from step 5a.
"""
import argparse
import json

import cv2
import numpy as np

from abb_client import AbbClient, load_crossings, quat_to_mat
from cam import Camera

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="192.168.125.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--cross", default="2,2", help="col,row of the crossing you align on the X")
args = ap.parse_args()

frame = json.load(open("cage_frame.json"))
top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]
col, row = map(int, args.cross.split(","))
c = min(top, key=lambda c: np.hypot(c["x"] - (100 + 100 * col), c["y"] - (100 + 100 * row)))
p_cross = np.array([c["x"], c["y"], c["z"] + 12.0])

rob = AbbClient(args.ip, args.port, timeout=600)
print("ping:", rob.ping())
print("set cage:", rob.set_cage(frame["pos"], frame["quat"]))
cam = Camera()
print(f"align crossing col {col}, row {row} on the X (~120 mm), restart the program, then press C in the window")

while True:
    color, depth = cam.grab()
    dist = cam.centre_depth(depth)
    v = cam.draw_x(color)
    ok = 90 <= dist <= 170
    cv2.putText(v, f"distance {dist} mm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if ok else (0, 165, 255), 2)
    cv2.putText(v, "C = capture   Q = quit", (10, cam.H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("teach camera view", v)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        raise SystemExit
    if k == ord("c"):
        break

t_f, q_f = rob.flange_in_cage()               # flange pose in cage frame
R_f = quat_to_mat(q_f)
p_tool = R_f.T @ (p_cross - t_f)              # crossing point expressed in the flange frame
print(f"flange in cage: {np.round(t_f, 1)}  quat {np.round(q_f, 5)}")
print(f"camera look point in flange frame: {np.round(p_tool, 1)} mm  (distance shown: {dist} mm)")
print("set camera tool:", rob.set_cam_tool(p_tool))
json.dump({"tool_pos": p_tool.tolist(), "look_quat": q_f.tolist(), "dist_mm": dist,
           "crossing": [col, row]}, open("camera_tool.json", "w"), indent=1)
print("saved camera_tool.json")
cam.close()
cv2.destroyAllWindows()
rob.close()
