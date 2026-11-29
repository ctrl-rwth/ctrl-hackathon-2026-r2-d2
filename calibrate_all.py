"""
CALIBRATE EVERYTHING - one script, fixed order, checks itself. Open in VS Code and press Run.

Before: RAPID program running (PP at RebarMain, Start), camera plugged in, a piece of TAPE on
        crossing fwd 5 / right 5 (5th bar away from the robot, 5th bar from the robot's right).
On the pendant use Tool = tool_tGun, Work object = wobj0 when jogging.
Every time the script asks you to jog: STOP the program, jog, START the program, then answer here.

  1  torch tip on the TAPED crossing                      (Enter)
  2  LINEAR jog only to crossing fwd 8 / right 5           (Enter)   -> cage position, angle, spacing
  3  camera: TAPED crossing on the red X, close (~20 cm)   (C in the camera window)
     -> robot makes the calibration moves by itself
  4  check: torch hovers above the taped crossing, then the camera looks at it   (Y = both right)
Saves taught.json + camera_look.json (old ones backed up).
"""
import json
import os
import shutil
import time

import cv2
import numpy as np

from abb_client import TGUN_POS, AbbClient, load_crossings, mat_to_quat, quat_to_mat
from cam import Camera
from vision import draw, find_crossing

IP, PORT = "192.168.125.1", 1025
A_FWD, A_RIGHT = 5, 5            # taped reference crossing
B_FWD, B_RIGHT = 8, 5            # second crossing (same column, further away)
CAGE_TOP = 370.0                 # top face of the cage in the drawing (mm)
MIN_TIP_CLEAR = 20.0             # torch tip above the cage top in the camera pose (mm)
CAL_STEP = 20.0                  # camera calibration moves (mm, done in + and - direction)

top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]


def crossing(fwd, right):
    c = min(top, key=lambda c: np.hypot(c["x"] - 100 * fwd, c["y"] - 100 * right))
    return c, np.array([c["x"], c["y"], c["z"] + 12.0])          # top of the upper bar


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def backup(fn):
    if os.path.exists(fn):
        b = fn.replace(".json", f"_backup_{time.strftime('%Y%m%d_%H%M%S')}.json")
        shutil.copy(fn, b)
        print(f"   (old {fn} saved as {b})")


rob = AbbClient(IP, PORT, timeout=900)
print("ping:", rob.ping())
print("work in robot base coordinates:", rob.set_cage((0, 0, 0), (1, 0, 0, 0)))

# ------------------------------------------------------------------ 1 + 2: torch -> cage
reuse = False
if os.path.exists("taught.json"):
    age_min = (time.time() - os.path.getmtime("taught.json")) / 60
    if age_min < 180:
        a = input(f"\nTorch/cage teaching from {age_min:.0f} min ago found - reuse it and go straight to the "
                  f"camera? (y = yes / n = teach the torch again) ").strip().lower()
        reuse = a.startswith("y")
if reuse:
    taught = json.load(open("taught.json"))
    o, R = np.array(taught["cage_pos"]), quat_to_mat(np.array(taught["cage_quat"]))
    d_fl, q_fc = np.array(taught["offset"]), np.array(taught["flange_quat"])
    cA = next(c for c in top if int(c["id"]) == taught["start_id"])
    pA = np.array([cA["x"], cA["y"], cA["z"] + 12.0])
    print(f"      reusing taught.json (crossing {taught['start_id']}, cage turned {taught['yaw_deg']:+.2f} deg)")
else:
    cA, pA = crossing(A_FWD, A_RIGHT)
    cB, pB = crossing(B_FWD, B_RIGHT)
    input(f"\n[1/4] STOP program, jog the WIRE TIP onto the TAPED crossing (fwd {A_FWD} / right {A_RIGHT}),\n"
          f"      torch held the way you want it for welding. START program. Press Enter here ")
    FA, qA = rob.flange_in_cage()
    RA = quat_to_mat(qA)
    print(f"      flange {np.round(FA, 1)}")
    while True:
        input(f"\n[2/4] STOP program, LINEAR jog only (do not rotate!) to crossing fwd {B_FWD} / right {B_RIGHT}.\n"
              f"      START program. Press Enter here ")
        FB, qB = rob.flange_in_cage()
        rot = np.degrees(np.arccos(np.clip((np.trace(RA.T @ quat_to_mat(qB)) - 1) / 2, -1, 1)))
        dm, dc = (FB - FA)[:2], (pB - pA)[:2]
        ratio = np.linalg.norm(dm) / np.linalg.norm(dc)
        print(f"      measured {np.linalg.norm(dm):.0f} mm, drawing {np.linalg.norm(dc):.0f} mm (ratio {ratio:.3f}), "
              f"torch rotated {rot:.1f} deg")
        if rot > 1.0:
            raise SystemExit("   !! the torch was ROTATED between step 1 and 2 - use LINEAR jog only. Start the script again.")
        if not 0.9 < ratio < 1.1:
            print(f"   !! {np.linalg.norm(dm):.0f} mm is not ~{np.linalg.norm(dc):.0f} mm - wrong crossing counted. Try again.")
            continue
        break
    yaw = np.arctan2(dm[1], dm[0]) - np.arctan2(dc[1], dc[0])
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    R = Rz(yaw)
    tipA = FA + RA @ TGUN_POS
    o = tipA - R @ pA                                   # cage corner in robot base
    d_fl = R.T @ (FA - o) - pA                          # flange offset from the crossing (cage frame)
    q_fc = mat_to_quat(R.T @ RA)                        # flange orientation in cage frame
    taught = {"cage_pos": o.tolist(), "cage_quat": mat_to_quat(R).tolist(), "offset": d_fl.tolist(),
              "flange_quat": q_fc.tolist(), "start_id": int(cA["id"]), "yaw_deg": float(np.degrees(yaw)),
              "scale_fwd": float(ratio), "scale_right": 1.0}
    backup("taught.json")
    json.dump(taught, open("taught.json", "w"), indent=1)
    print(f"      cage turned {np.degrees(yaw):+.2f} deg, spacing x{ratio:.4f} -> saved taught.json")
print("calibrate_all version 3 (Y fallback)")
print("set cage:", rob.set_cage(o, mat_to_quat(R)))
print("camera tool = flange:", rob.set_cam_tool((0, 0, 0)))

# ------------------------------------------------------------------ 3: camera
cam = Camera()
WIN = "calibration camera"


def detect(expected, radius, tries=3):
    r, color = None, None
    for _ in range(tries):
        color, depth = cam.grab_sharp()
        r = find_crossing(depth, expected=expected, radius=radius)
        if r["ok"]:
            break
    return r, color


while True:
    print(f"\n[3/4] STOP program, jog so the TAPED crossing is on the red X, camera ~15-25 cm away\n"
          f"      (torch tip must stay above the cage). START program, click the camera window, press C.")
    while True:
        color, depth = cam.grab()
        r = find_crossing(depth, expected=(cam.cx, cam.cy), radius=80)
        dist = cam.centre_depth(depth)
        v = draw(cam.draw_x(color), r, text=f"distance {dist} mm   {'crossing found' if r['ok'] else 'no crossing at X'}"
                 f"   C = capture   Q = quit")
        cv2.imshow(WIN, v)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            raise SystemExit("stopped")
        if k == ord("c"):
            break
    F, q = rob.flange_in_cage()
    tip_clear = (F + quat_to_mat(np.array(q)) @ TGUN_POS)[2] - CAGE_TOP
    if tip_clear < MIN_TIP_CLEAR:
        print(f"   !! torch tip only {tip_clear:+.0f} mm above the cage - go {MIN_TIP_CLEAR - tip_clear:.0f} mm higher")
        continue
    r0, _ = detect((cam.cx, cam.cy), 100)
    if not r0["ok"]:
        print("   !! no crossing detected at the X - more light / straighter view, press C again")
        continue
    u0, v0 = r0["u"], r0["v"]
    # calibration: 5 positions per direction (-20..+20 mm), 3 pictures each (median), the crossing is
    # tracked from one position to the next, then a straight-line fit with outlier removal.
    J = np.zeros((2, 2))
    good = True
    for k_ax in range(2):
        disp, pix = [0.0], [np.array([u0, v0])]
        for seq in ((10, 20), (-10, -20)):           # walk out from the centre, tracking the crossing
            prev = np.array([u0, v0])
            for dmm in seq:
                dxy = np.zeros(3)
                dxy[k_ax] = dmm
                if rob.nudge(F + dxy, q) != "DONE":
                    continue
                got = []
                for _ in range(3):
                    r, img = detect(tuple(prev), 90, tries=1)
                    if r["ok"]:
                        got.append([r["u"], r["v"]])
                if len(got) >= 2:
                    p = np.median(np.array(got), axis=0)
                    disp.append(float(dmm))
                    pix.append(p)
                    prev = p
                    cv2.imshow(WIN, draw(img, r, (u0, v0), f"calibration {'XY'[k_ax]} {dmm:+.0f} mm"))
                    cv2.waitKey(1)
            rob.nudge(F, q)
        disp, pix = np.array(disp), np.array(pix)
        keep = np.ones(len(disp), bool)
        for _ in range(2):                            # fit pixel = a + b * mm, drop the worst outlier
            if keep.sum() < 4:
                break
            A = np.stack([np.ones(keep.sum()), disp[keep]], 1)
            coef, *_ = np.linalg.lstsq(A, pix[keep], rcond=None)
            res = np.linalg.norm(pix - (coef[0] + np.outer(disp, coef[1])), axis=1)
            if res[keep].max() > 4.0:
                keep[np.argmax(np.where(keep, res, -1))] = False
        n = int(keep.sum())
        ok_dir = False
        if n >= 3:
            A = np.stack([np.ones(n), disp[keep]], 1)
            coef, *_ = np.linalg.lstsq(A, pix[keep], rcond=None)
            rms = np.sqrt(np.mean(np.sum((pix[keep] - (coef[0] + np.outer(disp[keep], coef[1]))) ** 2, 1)))
            print(f"      direction {'XY'[k_ax]}: {np.linalg.norm(coef[1]):.2f} px/mm, fit error {rms:.1f} px ({n} positions)")
            if rms <= 4.0 and not (n == 3 and rms > 2.5):
                J[:, k_ax] = coef[1]
                ok_dir = True
        else:
            print(f"      direction {'XY'[k_ax]}: crossing found at {n} of 5 positions")
        if not ok_dir:
            if k_ax == 1 and np.linalg.norm(J[:, 0]) > 0:
                # camera looks straight down -> Y is X turned by 90 deg, same scale.
                jx = J[:, 0]
                cand = [np.array([jx[1], -jx[0]]), np.array([-jx[1], jx[0]])]
                if n >= 2:                            # pick the turn that matches the Y pictures we did get
                    err = [np.sum((pix[keep] - (pix[0] + np.outer(disp[keep], c))) ** 2) for c in cand]
                    J[:, 1] = cand[int(np.argmin(err))]
                else:
                    J[:, 1] = cand[0]                 # default for a down-looking camera
                print(f"      direction Y: taken from X (turned 90 deg) -> {np.linalg.norm(J[:, 1]):.2f} px/mm  OK")
            else:
                print(f"   !! direction {'XY'[k_ax]}: not enough good pictures")
                good = False
                break
    if not good:
        print("   !! calibration failed - more light, camera a bit closer / straighter, press C again")
        continue
    nx, ny = np.linalg.norm(J[:, 0]), np.linalg.norm(J[:, 1])
    ang = np.degrees(np.arccos(abs(J[:, 0] @ J[:, 1]) / (nx * ny)))
    print(f"      {nx:.2f} px/mm along X, {ny:.2f} px/mm along Y, angle {ang:.0f} deg")
    if not (0.4 < nx < 6 and 0.4 < ny < 6 and ang > 45):
        print("   !! calibration values look wrong - press C again (straighter / closer view)")
        continue
    break

p_cross = pA                                        # taped crossing, top of the upper bar
look = {"look_offset": (F - p_cross).tolist(), "look_quat": list(map(float, q)), "u0": float(u0), "v0": float(v0),
        "J": J.tolist(), "crossing": int(cA["id"]), "tip_clear": float(tip_clear)}
backup("camera_look.json")
json.dump(look, open("camera_look.json", "w"), indent=1)
print("      saved camera_look.json")

# ------------------------------------------------------------------ 4: check
print("\n[4/4] check")
# flange pose of the taught torch pose, 50 mm higher -> move there and STAY (same command as the camera look)
res = rob.look(pA + d_fl + np.array([0, 0, 50.0]), q_fc)
print(f"      torch should now be 5 cm above the TAPED crossing ({res})")
input("      look at it, press Enter ")
res = rob.look(pA + np.array(look["look_offset"]), np.array(look["look_quat"]))
r, color = detect((u0, v0), 50 * max(nx, ny))
cv2.imshow(WIN, draw(color, r, (u0, v0), "Is the TAPED crossing on the X?  Y = yes   N = no"))
print("      camera window: is the TAPED crossing on the red X? Y = yes, N = no")
while True:
    k = cv2.waitKey(0) & 0xFF
    if k in (ord("y"), ord("n")):
        break
cam.close()
cv2.destroyAllWindows()
rob.close()
if k == ord("y"):
    print("\nCALIBRATION OK. Next: run_all.py (MODE = \"check\" first, then \"test\", then \"run\").")
else:
    print("\nNOT OK - start calibrate_all.py again and make sure steps 1 and 3 use the TAPED crossing.")
