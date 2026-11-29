"""
RE-LOCATE THE CAGE - run this when the cage has been moved. No jogging needed.

    python relocate.py                    (or open it in VS Code and press Run)

The camera goes to where the reference crossing (fwd 5 / right 5) used to be, finds and centres a crossing,
and asks you. In the camera window (click it first):
    Y        = yes, the crossing on the X is the reference crossing
    W / S    = no -> move one crossing further from / closer to the robot (then centre again)
    A / D    = no -> move one crossing to the left / right
    F        = search again (spiral around the current position)
    C        = centre again on the crossing nearest the X
    Q        = cancel, nothing is changed
Then the same for the second crossing (fwd 8 / right 5) -> cage rotation + bar spacing.
Updates taught.json (old one saved as taught_backup_<time>.json). camera_look.json stays valid.
"""
import argparse
import json
import shutil
import time

import cv2
import numpy as np

from abb_client import AbbClient, load_crossings, mat_to_quat, quat_to_mat
from cam import Camera
from vision import draw, find_crossing

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="192.168.125.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--fwd", type=int, default=5)
ap.add_argument("--right", type=int, default=5)
ap.add_argument("--fwd2", type=int, default=8, help="second crossing (0 = skip: translation only)")
ap.add_argument("--right2", type=int, default=5)
ap.add_argument("--search", type=float, default=200.0, help="max. search radius around the old position, mm")
args = ap.parse_args()

T = json.load(open("taught.json"))
CL = json.load(open("camera_look.json"))
look_off, look_q = np.array(CL["look_offset"]), np.array(CL["look_quat"])
J = np.array(CL["J"])
Jinv = np.linalg.inv(J)
u0, v0 = CL["u0"], CL["v0"]
PPM = float(np.linalg.svd(J, compute_uv=False)[0])
RAD = 50.0 * PPM                                      # detection window +-50 mm (no neighbours)
sx = T.get("scale_fwd", 0.9655)
sy = T.get("scale_right", 1.0)
top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]
start = next(c for c in top if int(c["id"]) == T["start_id"])


def crossing(fwd, right):
    return min(top, key=lambda c: np.hypot(c["x"] - 100 * fwd, c["y"] - 100 * right))


def nominal(c):
    x = start["x"] + sx * (c["x"] - start["x"])
    y = start["y"] + sy * (c["y"] - start["y"])
    return np.array([x, y, c["z"] + 12.0])


rob = AbbClient(args.ip, args.port, timeout=300)
print("ping:", rob.ping())
print("set cage (old position):", rob.set_cage(T["cage_pos"], T["cage_quat"]))
print("camera tool = flange:", rob.set_cam_tool((0, 0, 0)))
cam = Camera()
WIN = "relocate cage - Y yes | W/S/A/D other crossing | F search | C centre | Q cancel"


def detect(expected=None):
    for _ in range(3):
        color, depth = cam.grab_sharp()
        r = find_crossing(depth, expected=expected or (u0, v0), radius=RAD)
        if r["ok"]:
            return r, color
    return r, color


def show(color, r, text, text2=""):
    v = draw(color, r, (u0, v0), text)
    if text2:
        cv2.putText(v, text2, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(v, text2, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.imshow(WIN, v)
    return cv2.waitKey(1) & 0xFF                      # caller decides whether to use a key pressed now


def move_to(look0, off):
    return rob.nudge(look0 + np.array([off[0], off[1], 0.0]), look_q) == "DONE"


def centre(look0, off, label):
    """measure -> move -> measure until the crossing nearest the X sits on the X. Returns (ok, off)."""
    for _ in range(6):
        r, color = detect()
        show(color, r, f"{label}: centring ...", f"camera moved {off[0]:+.0f} fwd / {off[1]:+.0f} left mm")
        if not r["ok"]:
            return False, off
        step = -Jinv @ np.array([r["u"] - u0, r["v"] - v0])
        off = off + step
        if np.linalg.norm(step) < 0.8:
            return True, off
        if not move_to(look0, off):
            print("   robot can't move there")
            return False, off
    return True, off


def search(look0, off, label):
    """spiral search around the current position until a crossing is found and centred."""
    ring = [(0, 0)]
    for rad in np.arange(25, args.search + 1, 25):
        for a in np.arange(0, 360, 45):
            ring.append((rad * np.cos(np.radians(a)), rad * np.sin(np.radians(a))))
    base = off.copy()
    for dx, dy in ring:
        cand = base + np.array([dx, dy])
        if not move_to(look0, cand):
            continue
        r, color = detect()
        show(color, r, f"{label}: searching ...", f"camera moved {cand[0]:+.0f} fwd / {cand[1]:+.0f} left mm")
        if r["ok"] and np.hypot(r["u"] - u0, r["v"] - v0) < 20 * PPM:   # only a crossing close to the X
            ok, o2 = centre(look0, cand, label)
            if ok:
                return True, o2
    return False, base


def find_crossing_interactive(c, label):
    """Camera looks where crossing c should be (current cage frame); returns its offset (cage x, y) in mm."""
    look0 = nominal(c) + look_off
    res = rob.look(look0, look_q)
    if res != "DONE":
        raise SystemExit(f"camera can't look at the {label} ({res}) - move the robot closer to the cage")
    off = np.zeros(2)
    ok, off = centre(look0, off, label)
    if not ok:
        ok, off = search(look0, off, label)
    bar_x, bar_y = 100.0 * sx, 100.0 * sy
    print(f"\n{label}: is the crossing on the red X the {label}? Click the window: Y = yes, "
          f"W/S/A/D = other crossing, F = search, C = centre, Q = cancel")
    while True:
        r, color = detect()
        k = show(color, r, f"{label}? Y = yes   W/S/A/D = other crossing   F = search   Q = cancel",
                 f"{'crossing on the X' if ok else 'NO crossing centred'} - camera moved {off[0]:+.0f} fwd / "
                 f"{off[1]:+.0f} left mm from the old position")
        if k == 255:
            k = cv2.waitKey(30) & 0xFF
        if k == ord("y") and ok:
            return off
        if k == ord("q"):
            raise SystemExit("cancelled - taught.json NOT changed")
        moves = {ord("w"): (bar_x, 0), ord("s"): (-bar_x, 0), ord("a"): (0, bar_y), ord("d"): (0, -bar_y)}
        if k in moves:
            off = off + np.array(moves[k])
            if not move_to(look0, off):
                print("   robot can't move there")
                off = off - np.array(moves[k])
            ok, off = centre(look0, off, label)
        elif k == ord("f"):
            ok, off = search(look0, off, label)
        elif k == ord("c"):
            ok, off = centre(look0, off, label)


R_old = quat_to_mat(np.array(T["cage_quat"]))
o_old = np.array(T["cage_pos"])

# ---- 1) reference crossing -> translation
c1 = crossing(args.fwd, args.right)
p1 = nominal(c1)
d1 = find_crossing_interactive(c1, f"reference crossing (fwd {args.fwd} / right {args.right})")
o_new = o_old + R_old @ np.array([d1[0], d1[1], 0.0])
R_new = R_old
print(f"cage moved by {d1[0]:+.1f} mm fwd, {d1[1]:+.1f} mm left")
print("set cage (moved):", rob.set_cage(o_new, mat_to_quat(R_new)))

# ---- 2) second crossing -> rotation + spacing
yaw = 0.0
scale_new = sx
if args.fwd2:
    c2 = crossing(args.fwd2, args.right2)
    d2 = find_crossing_interactive(c2, f"second crossing (fwd {args.fwd2} / right {args.right2})")
    p2 = nominal(c2)
    v_draw = (p2 - p1)[:2]
    v_meas = v_draw + d2
    yaw = np.arctan2(v_meas[1], v_meas[0]) - np.arctan2(v_draw[1], v_draw[0])
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    # spacing along the direction of the two crossings (fwd if they lie along fwd)
    raw = np.array([c2["x"] - c1["x"], c2["y"] - c1["y"]])
    if abs(raw[0]) >= abs(raw[1]):
        scale_new = np.linalg.norm(v_meas) / abs(raw[0])
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    R_new2 = R_new @ Rz
    # keep crossing 1 where it was measured: o + R p1 = o' + R' p1 (scale change is about crossing 1 too)
    o_new = o_new + R_new @ p1 - R_new2 @ p1
    R_new = R_new2
    print(f"cage turned by {np.degrees(yaw):+.2f} deg, bar spacing fwd x{scale_new:.4f} of the drawing")

# ---- save
bak = f"taught_backup_{time.strftime('%Y%m%d_%H%M%S')}.json"
shutil.copy("taught.json", bak)
T["cage_pos"] = o_new.tolist()
T["cage_quat"] = mat_to_quat(R_new).tolist()
T["scale_fwd"] = float(scale_new)
T["yaw_deg"] = float(T.get("yaw_deg", 0.0) + np.degrees(yaw))
T["relocated"] = time.strftime("%Y-%m-%d %H:%M:%S")
json.dump(T, open("taught.json", "w"), indent=1)
print(f"\nsaved taught.json (old one: {bak})")
print(f"bar spacing fwd: {scale_new:.4f}  -> in run_all.py set \"scale_fwd\": None (uses this value)")
rob.set_cage(o_new, mat_to_quat(R_new))
cam.close()
cv2.destroyAllWindows()
rob.close()
