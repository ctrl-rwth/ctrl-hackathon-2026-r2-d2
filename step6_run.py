"""
STEP 6b - RUN from the taught pose: every crossing = the taught pose, shifted by the drawing distance.

    python step6_run.py --check                       # count reachable, no motion
    python step6_run.py --max 1 --above 50            # the taught crossing, 5 cm above
    python step6_run.py --max 5 --above 20            # 5 crossings, 2 cm above
    python step6_run.py --max 5 --circle --above 10   # weld circles 1 cm extra above
    python step6_run.py --circle                      # all reachable crossings
    python step6_run.py --max 1 --arc --gap 15        # half circle around the upper bar, 15 mm from the steel
    python step6_run.py --arc --gap 3                 # all crossings, 3 mm from the steel
    python step6_run.py --max 1 --arc --plane xz --edge 18 --edge_side right   # around the lower bar
    python step6_run.py --cam --dry --confirm --max 5  # camera: look, correct, tied/open - no welding
    python step6_run.py --cam --confirm --arc ...       # camera + weld the open ones
"""
import sys

if len(sys.argv) == 1:
    # started with the Run button / without settings -> use the settings in run_all.py
    print("step6_run.py was started without settings.")
    print("-> Open run_all.py and press Run there (all settings are at the top of that file).")
    sys.exit(0)

import argparse
import json
import re
import time

import numpy as np

from abb_client import TGUN_POS, TGUN_QUAT, AbbClient, load_crossings, mat_to_quat, quat_to_mat

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="192.168.125.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--check", action="store_true")
ap.add_argument("--order", choices=["snake", "nearest"], default="snake",
                help="snake: start at the right-most column nearest the robot, go along the column, "
                     "then the next column back (zig-zag). nearest: start at the taught crossing.")
ap.add_argument("--min_fwd", type=int, default=0, help="start from this fwd number (skip bars nearer the robot)")
ap.add_argument("--min_right", type=int, default=0, help="start from this column (counted from the robot's right)")
ap.add_argument("--servo", type=int, default=5,
                help="cam: max. measure->move->measure-again steps per crossing (1 = measure once)")
ap.add_argument("--max_fwd", type=int, default=0,
                help="only crossings up to this fwd number (bar counted away from the robot), 0 = no limit")
ap.add_argument("--skip_edge", type=int, default=0,
                help="skip the outer N rows/columns of crossings (cage edges: stirrup bends, hooks, laps)")
ap.add_argument("--max", type=int, default=0)
ap.add_argument("--above", type=float, default=0.0, help="mm above the crossing (vertical)")
ap.add_argument("--circle", action="store_true", help="horizontal circle above the crossing")
ap.add_argument("--arc", action="store_true", help="half circle AROUND the upper bar (side-top-side)")
ap.add_argument("--gap", type=float, default=3.0, help="arc: distance wire tip <-> bar surface, mm")
ap.add_argument("--plane", choices=["yz", "xz"], default="yz",
                help="yz = arc over the UPPER bar (as before); xz = move to the edge of the upper bar and "
                     "arc over the LOWER bar (the one running left-right)")
ap.add_argument("--edge", type=float, default=18.0,
                help="xz: how far from the crossing centre (sideways) the arc is done, mm")
ap.add_argument("--nozzle", type=float, default=16.0, help="xz: nozzle outer diameter, mm (for the edge check)")
ap.add_argument("--edge_side", choices=["left", "right"], default="right",
                help="xz: edge on the robot's left or right side of the upper bar")
ap.add_argument("--side_tilt", type=float, default=20.0,
                help="xz: torch also leans this many deg sideways TOWARDS the crossing "
                     "(right edge -> leans left, left edge -> leans right)")
ap.add_argument("--tilt", type=float, default=30.0,
                help="arc: torch leans this many degrees at the sides, pointing at the bar (0 = no rotation)")
ap.add_argument("--weld_shift_fwd", type=float, default=0.0,
                help="move the WELD spot by this many bar spacings forward (+ = away from the robot, - = towards)")
ap.add_argument("--auto_shift", action="store_true",
                help="cam: detect if camera and torch were taught on different crossings and shift the weld "
                     "spot to the crossing the camera looks at")
ap.add_argument("--weld_shift_right", type=float, default=0.0,
                help="move the WELD spot by this many bar spacings to the left (+) / right (-)")
ap.add_argument("--down", type=float, default=0.0,
                help="fine-tune: move the arc/target this many mm DOWN (negative = up)")
ap.add_argument("--side", type=float, default=0.0,
                help="fine-tune: move it this many mm towards the robot's LEFT (negative = right)")
ap.add_argument("--scale_fwd", type=float, default=None,
                help="real/drawing spacing along the fwd direction (from teaching; 1 = drawing)")
ap.add_argument("--scale_right", type=float, default=None, help="same along the right direction")
# ---- camera (needs camera_look.json from step7_teach_camera.py)
ap.add_argument("--cam", action="store_true", help="look at each crossing first: correct position + tied/open")
ap.add_argument("--confirm", action="store_true", help="cam: show image + guess, you press Y (tied) / N (open)")
ap.add_argument("--dry", action="store_true", help="cam: only look + decide, never weld")
ap.add_argument("--hover_check", action="store_true",
                help="instead of welding: torch goes 50 mm above the weld spot and waits for Enter")
ap.add_argument("--nocorrect", action="store_true", help="cam: do not correct the position")
ap.add_argument("--maxcorr", type=float, default=15.0, help="cam: largest allowed correction, mm")
ap.add_argument("--thresh", type=float, default=0.5, help="cam: p(tied) above this = tied")
ap.add_argument("--notie", action="store_true", help="cam: skip tied/open check (weld all)")
ap.add_argument("--unsure", type=float, nargs=2, default=[0.35, 0.65], metavar=("LO", "HI"),
                help="cam: p_tied between LO and HI = unsure -> look again from other viewpoints")
ap.add_argument("--views", type=int, default=4, help="cam: max. extra viewpoints when unsure")
ap.add_argument("--view_shift", type=float, default=20.0, help="cam: sideways shift of the extra viewpoints, mm")
args = ap.parse_args()

T = json.load(open("taught.json"))
d_fl, q_fl = np.array(T["offset"]), np.array(T["flange_quat"])
# Use the real wire tip (tool_tGun) as TCP, so rotations turn around the tip, not the flange.
# Same robot poses as the taught flange pose: tip = flange + R_flange * tip_offset.
R_fl = quat_to_mat(q_fl)
d = d_fl + R_fl @ TGUN_POS                         # wire tip offset from the crossing, cage frame
qf = mat_to_quat(R_fl @ quat_to_mat(TGUN_QUAT))    # torch (TCP) orientation in cage frame
rob = AbbClient(args.ip, args.port, timeout=180)
print("ping:", rob.ping())
print("torch tool = tool_tGun (wire tip):", rob.set_torch_tool(TGUN_POS, TGUN_QUAT))
print("set cage:", rob.set_cage(T["cage_pos"], T["cage_quat"]))

top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]
start = next(c for c in top if int(c["id"]) == T["start_id"])


sx = args.scale_fwd if args.scale_fwd is not None else T.get("scale_fwd", 1.0)
sy = args.scale_right if args.scale_right is not None else T.get("scale_right", 1.0)
print(f"spacing scale: fwd {sx:.4f}  right {sy:.4f}")
if args.weld_shift_fwd or args.weld_shift_right:
    print(f"weld spot shifted by {args.weld_shift_fwd:+g} bar(s) fwd, {args.weld_shift_right:+g} bar(s) left")


corr = np.zeros(2)                                   # camera correction for the current crossing (cage x, y)


def nominal(c, dz=12.0):
    x = start["x"] + sx * (c["x"] - start["x"])      # measured spacing instead of drawing spacing
    y = start["y"] + sy * (c["y"] - start["y"])
    return np.array([x, y, c["z"] + dz])


def target(c, above=0.0, dz=12.0):
    """dz: 12 = top of the upper bar (taught point), 6 = axis of the upper bar."""
    p = nominal(c, dz) + np.array([corr[0], corr[1] + args.side, above - args.down])
    p += np.array([100.0 * sx * args.weld_shift_fwd, 100.0 * sy * args.weld_shift_right, 0.0])
    return p + d


cam = model = None
if args.cam:
    import os

    import cv2
    import joblib

    from cam import Camera
    from tie_features import features
    from vision import draw, find_crossing
    CL = json.load(open("camera_look.json"))
    # camera_look.json must come from the SAME teaching as taught.json (calibrate_all.py), else the camera
    # looks at a different crossing than the torch welds.
    if (os.path.getmtime("camera_look.json") < os.path.getmtime("taught.json")
            or int(CL.get("crossing", -1)) != int(T["start_id"])):
        raise SystemExit("!! camera_look.json is OLDER than taught.json (or from another crossing): the camera "
                         "calibration does not match the torch teaching.\n   Run calibrate_all.py to the end "
                         "(until 'saved camera_look.json' and the Y check), then run again.")
    look_off, look_q = np.array(CL["look_offset"]), np.array(CL["look_quat"])
    Jinv = np.linalg.inv(np.array(CL["J"]))
    u0, v0 = CL["u0"], CL["v0"]
    PPM = float(np.linalg.svd(np.array(CL["J"]), compute_uv=False)[0])   # px per mm (largest)
    RAD = 50.0 * PPM                                  # search only +-50 mm around the expected crossing
    tip_rel = (look_off + quat_to_mat(look_q) @ TGUN_POS)[2]      # torch tip vs cage top (look_off is from the bar top)
    if tip_rel < 15:
        raise SystemExit(f"camera_look.json is not safe: in the camera pose the torch tip is {tip_rel:+.0f} mm "
                         f"relative to the cage top. Teach the camera again higher (step7_teach_camera.py).")
    print(f"camera pose: torch tip {tip_rel:+.0f} mm above the cage top - OK")
    # In the camera pose the camera looks at the crossing right under the torch tip. Where is the tip,
    # relative to the crossing the TORCH teaching calls the same crossing?
    tip_xy = (look_off + quat_to_mat(look_q) @ TGUN_POS)[:2]
    print(f"camera pose: torch tip is {tip_xy[0]:+.0f} mm fwd, {tip_xy[1]:+.0f} mm left of the crossing the camera "
          f"looks at (that is the camera-torch distance, not an error)")
    if args.weld_shift_fwd or args.weld_shift_right:
        print(f"weld spot shift in use: {args.weld_shift_fwd:+g} bar(s) fwd, {args.weld_shift_right:+g} bar(s) left")
    print("camera tool = flange:", rob.set_cam_tool((0, 0, 0)))
    cam = Camera()
    if not args.notie:
        if os.path.exists("tie_classifier.joblib"):
            model = joblib.load("tie_classifier.joblib")["model"]
        elif not args.confirm:
            print("no tie_classifier.joblib -> every crossing treated as OPEN (use --confirm to decide yourself)")
    for lab in ("tied", "open"):
        os.makedirs(os.path.join("dataset_auto", lab), exist_ok=True)


def crop_at(img, u, v, b):
    u, v, h = int(round(u)), int(round(v)), b // 2
    pad = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_REPLICATE)
    return pad[v:v + b, u:u + b]


last_dev = None                                      # last measured deviation camera vs drawing
unsure_ids = []                                      # crossings still unsure after all viewpoints


def camera_check(c):
    """Look at crossing c. Returns (decision 'tied'/'open'/'skip'/'stop', info text)."""
    global corr, last_dev
    last_dev = None
    corr = np.zeros(2)
    look0 = nominal(c) + look_off
    res = rob.look(look0, look_q)
    if res != "DONE":
        return "skip", f"camera can't look there ({res})"
    total = np.zeros(2)                               # accumulated correction (cage x, y, mm)
    det, color, depth, info = None, None, None, ""
    u, v = cam.cx, cam.cy
    steps = []
    for it in range(max(1, args.servo)):
        for _ in range(4):
            color, depth = cam.grab_sharp()
            det = find_crossing(depth, expected=(u0, v0), radius=RAD)
            if det["ok"]:
                break
        if not det["ok"]:
            break
        u, v = det["u"], det["v"]
        step = -Jinv @ np.array([u - u0, v - v0])     # remaining offset seen in this image
        steps.append(float(np.linalg.norm(step)))
        if np.linalg.norm(total + step) > args.maxcorr:
            total = total + step
            break
        total = total + step
        if np.linalg.norm(step) < 1.0 or it == args.servo - 1:
            break
        # move the camera by the measured offset and look again (small straight move)
        if rob.nudge(look0 + np.array([total[0], total[1], 0.0]), look_q) != "DONE":
            break
    if det is not None and det["ok"]:
        dc = total
        n = float(np.linalg.norm(dc))
        if len(steps) > 1:
            print("      camera steps: " + " -> ".join(f"{s:.1f}" for s in steps) + " mm remaining")
        # positions in the cage drawing (mm, from the cage corner) - drawing vs what the camera sees
        pd = nominal(c)[:2]
        pm = pd + dc
        fwd_txt = f"{abs(dc[0]):.1f} mm {'further' if dc[0] >= 0 else 'closer'}"
        side_txt = f"{abs(dc[1]):.1f} mm {'left' if dc[1] >= 0 else 'right'}"
        last_dev = {"drawing_xy": pd.round(1).tolist(), "camera_xy": pm.round(1).tolist(),
                    "dx_fwd": round(float(dc[0]), 1), "dy_left": round(float(dc[1]), 1),
                    "dist": round(n, 1), "used": bool(n <= args.maxcorr and not args.nocorrect)}
        print(f"      position: drawing ({pd[0]:6.1f}, {pd[1]:6.1f})  camera ({pm[0]:6.1f}, {pm[1]:6.1f}) mm  ->  "
              f"{fwd_txt}, {side_txt}  (total {n:.1f} mm)")
        info = f"dev {n:.1f} mm ({dc[0]:+.1f} fwd, {dc[1]:+.1f} left)"
        if n > args.maxcorr:
            info += " TOO BIG - not used"
            print(f"      (more than {args.maxcorr:.0f} mm - probably a wrong detection, drawing position used)")
        elif not args.nocorrect:
            corr = dc
            print(f"      -> torch target corrected by ({dc[0]:+.1f} fwd, {dc[1]:+.1f} left) mm")
    else:
        info = "crossing not found - no correction"
        print("      camera: crossing not found in the image - drawing position used")
    p_tied, decision = None, "open"
    extra_views = []
    crop, dcrop = crop_at(color, u, v, cam.box), crop_at(depth, u, v, cam.box)
    if model is not None:
        p_tied = float(model.predict_proba([features(crop, dcrop)])[0, 1])
        probs = [p_tied]
        lo, hi = args.unsure
        if lo < p_tied < hi and args.views > 0:
            # unsure: look again from other viewpoints (straight shifts, camera 20 mm higher - never lower)
            J = np.array(CL["J"])
            look_now = look0 + np.array([total[0], total[1], 0.0])
            sh = args.view_shift
            for dxy in [(sh, 0), (-sh, 0), (0, sh), (0, -sh)][: args.views]:
                off = np.array([dxy[0], dxy[1], 20.0])
                if rob.nudge(look_now + off, look_q) != "DONE":
                    continue
                c2, d2 = cam.grab_sharp()
                exp = np.array([u, v]) + J @ np.array(dxy)          # where the crossing should appear now
                det2 = find_crossing(d2, expected=tuple(exp), radius=RAD)
                uu, vv = (det2["u"], det2["v"]) if det2["ok"] else exp
                cr2, dcr2 = crop_at(c2, uu, vv, cam.box), crop_at(d2, uu, vv, cam.box)
                pv = float(model.predict_proba([features(cr2, dcr2)])[0, 1])
                probs.append(pv)
                ts = time.strftime("%Y%m%d_%H%M%S")
                extra_views.append((cr2, c2, d2, f"{ts}_c{int(c['id']):03d}_v{len(probs) - 1}"))
                if abs(np.mean(probs) - 0.5) > 0.2 and len(probs) >= 3:
                    break                                          # clear enough now
            rob.nudge(look_now + np.array([0, 0, 20.0]), look_q)   # end above the crossing, not lower
            print(f"      unsure (p_tied {probs[0]:.2f}) -> {len(probs) - 1} more view(s): "
                  + ", ".join(f"{p:.2f}" for p in probs[1:]) + f"  -> mean {np.mean(probs):.2f}")
        p_tied = float(np.mean(probs))
        decision = "tied" if p_tied >= args.thresh else "open"
        info += f"  p_tied {p_tied:.2f}" + (f" ({len(probs)} views)" if len(probs) > 1 else "")
        if lo < p_tied < hi and len(probs) > 1:
            info += " STILL UNSURE - check by eye"
            unsure_ids.append(int(c["id"]))
    txt = f"{decision.upper()}  {info}"
    view = draw(color, det, (u0, v0), txt)
    if last_dev:
        t2 = (f"drawing ({last_dev['drawing_xy'][0]:.0f},{last_dev['drawing_xy'][1]:.0f})  camera "
              f"({last_dev['camera_xy'][0]:.0f},{last_dev['camera_xy'][1]:.0f}) mm  ->  {last_dev['dist']:.1f} mm off"
              f"{'' if last_dev['used'] else '  (not used)'}")
        cv2.putText(view, t2, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(view, t2, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    if args.confirm:
        cv2.putText(view, "Y=tied  N=open  Enter=accept  Q=stop", (10, cam.H - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    zoom = cv2.resize(crop, (cam.H, cam.H), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("crossing check", np.hstack([view, zoom]))
    if args.confirm:
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k in (ord("y"), ord("n"), 13, ord("q")):
                break
        if k == ord("q"):
            return "stop", info
        decision = {ord("y"): "tied", ord("n"): "open"}.get(k, decision)
    else:
        cv2.waitKey(300)
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join("dataset_auto", decision, f"{ts}_c{int(c['id']):03d}")
    cv2.imwrite(base + "_color.png", color)
    cv2.imwrite(base + "_depth.png", depth)
    cv2.imwrite(base + "_crop.png", crop)
    for cr2, c2, d2, nm in extra_views:                    # extra viewpoints, same final label
        b2 = os.path.join("dataset_auto", decision, nm)
        cv2.imwrite(b2 + "_color.png", c2)
        cv2.imwrite(b2 + "_depth.png", d2)
        cv2.imwrite(b2 + "_crop.png", cr2)
    return decision, info


if args.arc:
    print(f"arc radius {6 + args.gap:.1f} mm (bar radius 6 + gap {args.gap:.1f}):", rob.set_arc_radius(6 + args.gap))
    print(f"torch lean at the sides {args.tilt:.0f} deg:", rob.set_arc_tilt(args.tilt))
    print(f"arc plane {args.plane.upper()}:", rob.set_arc_plane(1 if args.plane == "yz" else 2))
    if args.plane == "xz":
        # minimum distance tip <-> upper bar centre so the nozzle does not touch the upper bar:
        # bar radius + nozzle radius + 2 mm clearance + lean of the nozzle over ~15 mm height
        min_edge = 6 + args.nozzle / 2 + 2 + 15 * np.tan(np.radians(args.side_tilt))
        print(f"edge {args.edge:.0f} mm from the upper bar centre (minimum for nozzle {args.nozzle:.0f} mm "
              f"and side lean {args.side_tilt:.0f} deg: {min_edge:.0f} mm)")
        if args.edge < min_edge:
            print(f"!! WARNING: --edge {args.edge:.0f} is too small - the nozzle will hit the upper bar. "
                  f"Use --edge {np.ceil(min_edge):.0f} or more, or less --side_tilt.")
        # edge on the right (-Y) -> nozzle must point to +Y (left), i.e. positive rotation about X
        st = args.side_tilt if args.edge_side == "right" else -args.side_tilt
        print(f"side lean {abs(st):.0f} deg towards the crossing:", rob.set_side_tilt(st))
    else:
        rob.set_side_tilt(0)


# robot base position in cage coordinates (to skip crossings that are obviously too far)
Rc = quat_to_mat(np.array(T["cage_quat"]))
base_xy = (Rc.T @ (-np.array(T["cage_pos"])))[:2]
near = [c for c in top if np.hypot(c["x"] - base_xy[0], c["y"] - base_xy[1]) < 1350]
if args.min_fwd:
    near = [c for c in near if round(c["x"] / 100) >= args.min_fwd]
if args.min_right:
    near = [c for c in near if round(c["y"] / 100) >= args.min_right]
if args.max_fwd:
    near = [c for c in near if round(c["x"] / 100) <= args.max_fwd]
    print(f"only crossings up to fwd {args.max_fwd}")
if args.skip_edge:
    xs = sorted({round(c["x"] / 100) for c in top})
    ys = sorted({round(c["y"] / 100) for c in top})
    kx, ky = xs[args.skip_edge:-args.skip_edge], ys[args.skip_edge:-args.skip_edge]
    near = [c for c in near if round(c["x"] / 100) in kx and round(c["y"] / 100) in ky]
    print(f"skipping the outer {args.skip_edge} row(s)/column(s) of the cage")

if args.check:                                       # full check only on request (slow on the controller)
    reach = []
    for c in sorted(near, key=lambda c: np.hypot(c["x"] - start["x"], c["y"] - start["y"])):
        if rob.reachable(target(c), qf):
            reach.append(c)
    print(f"reachable top crossings: {len(reach)}/{len(top)}")
else:
    reach = near                                     # unreachable ones just answer "NO" and are skipped
    print(f"{len(near)} crossings within reach distance")

if args.order == "snake":
    # columns = crossings with the same "right" number (counted from the robot's right side);
    # first column = right-most, walk it away from the robot, the next one back, ...
    cols = {}
    for c in reach:
        cols.setdefault(round(c["y"] / 100), []).append(c)
    order = []
    for k, key in enumerate(sorted(cols)):
        col = sorted(cols[key], key=lambda c: c["x"])
        order += col if k % 2 == 0 else col[::-1]
    if order:
        f = order[0]
        print(f"order: zig-zag, starting at fwd {round(f['x'] / 100)} / right {round(f['y'] / 100)}, "
              f"{len(cols)} columns")
else:
    order, left = [], list(reach)
    cur = start if start in left else (left[0] if left else None)
    while cur is not None:
        order.append(cur)
        left.remove(cur)
        cur = min(left, key=lambda c: np.hypot(c["x"] - cur["x"], c["y"] - cur["y"])) if left else None
if args.max:
    order = order[: args.max]

if not args.check:
    t_start = time.time()
    stats = {"tied": 0, "welded": 0, "weld_failed": 0, "no_view": 0}
    log = []
    for n, c in enumerate(order, 1):
        t0 = time.time()
        name = f"[{n:3d}/{len(order)}] crossing {int(c['id']):3d} (fwd {round(c['x'] / 100):2d}, right {round(c['y'] / 100):2d})"
        info = ""
        decision = "open"
        print(name)
        if cam is not None:
            decision, info = camera_check(c)
            if decision == "stop":
                break
            if decision == "skip":
                stats["no_view"] += 1
                print(f"      camera can't look there - skipped")
                log.append({"id": int(c["id"]), "result": "no_view"})
                continue
            if decision == "tied" and not args.hover_check:
                stats["tied"] += 1
                print(f"      TIED  -> no welding needed" + (f"   (p_tied {info.split('p_tied')[1].strip()})" if 'p_tied' in info else ""))
                log.append({"id": int(c["id"]), "result": "tied", "info": info, "deviation": last_dev})
                continue
            if args.dry:
                print(f"      OPEN  -> would be welded (dry run)")
                log.append({"id": int(c["id"]), "result": "open_dry", "info": info, "deviation": last_dev})
                continue
        if args.hover_check:
            if args.arc and args.plane == "xz":
                p = target(c, 50.0, dz=-6.0)
                p[1] += args.edge if args.edge_side == "left" else -args.edge
            else:
                p = target(c, 50.0, dz=12.0)
            pc = p - d                                         # weld spot in cage (drawing) coordinates
            print(f"      CHECK: torch goes 50 mm above the weld spot of crossing {int(c['id'])} "
                  f"(fwd {round(c['x'] / 100)}, right {round(c['y'] / 100)})")
            print(f"             weld spot in cage coordinates: x {pc[0]:.0f} mm (fwd), y {pc[1]:.0f} mm (from right), "
                  f"camera shift {corr[0]:+.1f}/{corr[1]:+.1f} mm")
            res = rob.visit(p, qf)
            print(f"             robot: {res}")
            input("             is the torch above the SAME crossing the camera showed? Enter = next ")
            log.append({"id": int(c["id"]), "result": "hover_check", "robot": res})
            continue
        print(f"      OPEN  -> welding ..." + (f" (p_tied {info.split('p_tied')[1].strip()})" if 'p_tied' in info else ""),
              end="", flush=True)
        try:
            if args.arc and args.plane == "xz":
                # axis of the LOWER bar (6 mm below the contact point), at the edge of the upper bar
                p = target(c, args.above, dz=-6.0)
                p[1] += args.edge if args.edge_side == "left" else -args.edge
                print(f"[torch {args.edge:.0f} mm {args.edge_side} of the upper bar centre, camera shift "
                      f"{corr[0]:+.1f} fwd / {corr[1]:+.1f} left] ...", end="", flush=True)
                res = rob.weld_arc(p, qf)
            elif args.arc:
                res = rob.weld_arc(target(c, args.above, dz=6.0), qf)
            else:
                res = (rob.weld_circle if args.circle else rob.visit)(target(c, args.above), qf)
        except TimeoutError:
            print(" robot did not answer -> it stopped. Check the FlexPendant event log.")
            break
        m_tilt = re.search(r"tilt (-?\d+)", res)
        m_ext = re.search(r"ext (\d+)", res)
        ext = int(m_ext.group(1)) if m_ext else 0
        reason = res.split()[-1] if res.split() and not res.split()[-1].lstrip("-").isdigit() \
            and "=" not in res.split()[-1] else ""
        reason_txt = ""
        if "singularity" in res:
            reason_txt = "near a wrist SINGULARITY"
        elif "limit" in res or "spin" in res:
            reason_txt = "near a JOINT LIMIT"
        elif "reach" in res or "region" in res:
            reason_txt = "at the edge of the reachable / safe region"
        if res.startswith("DONE"):
            stats["welded"] += 1
            tilt_used = int(m_tilt.group(1)) if m_tilt else 0
            print(f" done ({time.time() - t0:.0f}s, lean {tilt_used} deg)")
            if ext > 0:
                stats["extended"] = stats.get("extended", 0) + 1
                print(f"      !! {reason_txt or 'hard to reach'}: robot went to the nearest safe point, "
                      f"torch {ext} mm further from the joint")
                print(f"      !! -> extend the wire stick-out by {ext} mm for this crossing to reach the joint")
            elif tilt_used < args.tilt and reason_txt:
                print(f"      (lean reduced to {tilt_used} deg - {reason_txt})")
        else:
            stats["weld_failed"] += 1
            print(f" NOT possible here - {reason_txt or res} even with the torch {20} mm further away "
                  f"-> weld by hand")
        log_ext = ext
        log.append({"id": int(c["id"]), "result": "welded" if res.startswith("DONE") else "weld_failed",
                    "robot": res, "info": info, "deviation": last_dev if cam is not None else None,
                    "extra_stickout_mm": log_ext})
    total = time.time() - t_start
    print(f"\n==== SUMMARY: {len(log)} crossings checked in {total / 60:.1f} min ====")
    print(f"  already tied (no welding needed): {stats['tied']}")
    print(f"  open -> welded:                   {stats['welded']}")
    if stats.get("extended"):
        exts = [l for l in log if l.get("extra_stickout_mm")]
        print(f"  welded from further away:         {len(exts)}  (wire stick-out to extend: "
              + ", ".join(f"#{l['id']}: +{l['extra_stickout_mm']} mm" for l in exts) + ")")
    if stats["weld_failed"]:
        print(f"  open but not reachable for weld:  {stats['weld_failed']}  (weld by hand: "
              + ", ".join(f"#{l['id']}" for l in log if l["result"] == "weld_failed") + ")")
    if stats["no_view"]:
        print(f"  camera could not look:            {stats['no_view']}")
    if unsure_ids:
        print(f"  still unsure after extra views:   {len(unsure_ids)}  (check by eye: "
              + ", ".join(f"#{i}" for i in unsure_ids) + ")")
    devs = [l["deviation"] for l in log if l.get("deviation")]
    if devs:
        d = np.array([v["dist"] for v in devs])
        worst = max(devs, key=lambda v: v["dist"])
        wid = next(l["id"] for l in log if l.get("deviation") is worst)
        print(f"  position vs drawing (camera):     mean {d.mean():.1f} mm, max {d.max():.1f} mm "
              f"(crossing {wid}), {int((d > 5).sum())} crossings more than 5 mm off")
    fn = f"run_{time.strftime('%Y%m%d_%H%M%S')}.json"
    json.dump(log, open(fn, "w"), indent=1)
    print(f"  details saved in {fn}")
if cam is not None:
    cam.close()
    cv2.destroyAllWindows()
rob.close()
