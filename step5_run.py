"""
STEP 5 - REAL ROBOT: look at every reachable crossing, decide tied/open, weld-circle the open ones.

    python step5_run.py --ip 192.168.125.1 --max 5 --confirm     # first test: 5 crossings, you confirm
    python step5_run.py --ip 192.168.125.1 --confirm              # all, you confirm each decision
    python step5_run.py --ip 192.168.125.1                        # fully automatic
    python step5_run.py --ip 127.0.0.1 --nocam                    # simulation (no camera): all treated as open

--confirm : window shows the image + the model's guess.  Y = tied, N = open, Enter = accept guess,
            Q = stop.  Your answers are saved as a clean dataset in dataset_auto/ (retrain with it!).
--dry     : only look + classify, never weld.
Needs cage_frame.json (5a) and camera_tool.json (5b), tie_classifier.joblib (4b).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from abb_client import AbbClient, back_off, load_crossings, quadrant_towards, torch_pose

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="192.168.125.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--max", type=int, default=0)
ap.add_argument("--confirm", action="store_true")
ap.add_argument("--dry", action="store_true")
ap.add_argument("--nocam", action="store_true")
ap.add_argument("--thresh", type=float, default=0.5, help="p(tied) above this = tied")
ap.add_argument("--above", type=float, default=0.0,
                help="stop this many mm short of the crossing along the torch axis (safety test)")
args = ap.parse_args()

frame = json.load(open("cage_frame.json"))
cage_pos, cage_q = np.array(frame["pos"]), np.array(frame["quat"])
rob = AbbClient(args.ip, args.port, timeout=300)
print("ping:", rob.ping())
print("set cage:", rob.set_cage(cage_pos, cage_q))

cam = model = None
if not args.nocam:
    import joblib
    from cam import Camera
    from tie_features import features
    camtool = json.load(open("camera_tool.json"))
    print("set camera tool:", rob.set_cam_tool(camtool["tool_pos"]))
    look_q = np.array(camtool["look_quat"])
    model = joblib.load("tie_classifier.joblib")["model"] if os.path.exists("tie_classifier.joblib") else None
    if model is None and not args.confirm:
        raise SystemExit("no tie_classifier.joblib - run step4b_train.py or use --confirm")
    cam = Camera()
    for lab in ("tied", "open"):
        os.makedirs(os.path.join("dataset_auto", lab), exist_ok=True)

# robot base position in cage coordinates (for choosing the torch quadrant)
from abb_client import quat_to_mat
Rc = quat_to_mat(cage_q)
robot_in_cage = (Rc.T @ (-cage_pos))[:2]

top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]
cands = []
for c in top:
    pos, q = torch_pose(c, quadrant=quadrant_towards(c, robot_in_cage))
    if rob.reachable(pos, q):
        cands.append(c)
print(f"torch can reach {len(cands)}/{len(top)} top crossings")

rows = {}
for c in cands:
    rows.setdefault(round(c["y"] / 50), []).append(c)
order = []
for k, key in enumerate(sorted(rows)):
    r = sorted(rows[key], key=lambda c: c["x"])
    order += r if k % 2 == 0 else r[::-1]
if args.max:
    order = order[: args.max]

log = []
t_start = time.time()
for n, c in enumerate(order, 1):
    cid = int(c["id"])
    t0 = time.time()
    decision, p_tied = "open", None
    if cam is not None:
        look_pos = np.array([c["x"], c["y"], c["z"] + 12.0])
        res = rob.look(look_pos, look_q)
        if res != "DONE":
            print(f"[{n}/{len(order)}] crossing {cid}: camera can't get there ({res}) - skipped")
            log.append({"id": cid, "result": "no_view"})
            continue
        color, depth = cam.grab(skip=5)                    # let the image settle after the move
        crop, dcrop = cam.crop(color), cam.crop(depth)
        if model is not None:
            p_tied = float(model.predict_proba([features(crop, dcrop)])[0, 1])
            decision = "tied" if p_tied >= args.thresh else "open"
        if args.confirm:
            v = cam.draw_x(color)
            guess = f"model: {decision.upper()} (p_tied={p_tied:.2f})" if p_tied is not None else "no model"
            cv2.putText(v, guess, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(v, "Y=tied  N=open  Enter=accept  Q=stop", (10, cam.H - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            zoom = cv2.resize(crop, (cam.H, cam.H), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("crossing check", np.hstack([v, zoom]))
            while True:
                k = cv2.waitKey(0) & 0xFF
                if k in (ord("y"), ord("n"), 13, ord("q")):
                    break
            if k == ord("q"):
                break
            if k == ord("y"):
                decision = "tied"
            elif k == ord("n"):
                decision = "open"
            if decision == "open" and p_tied is None:
                pass
        ts = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join("dataset_auto", decision, f"{ts}_c{cid:03d}")
        cv2.imwrite(base + "_color.png", color)
        cv2.imwrite(base + "_depth.png", depth)
        cv2.imwrite(base + "_crop.png", crop)

    action = "-"
    if decision == "open" and not args.dry:
        pos, q = torch_pose(c, quadrant=quadrant_towards(c, robot_in_cage))
        action = rob.weld_circle(back_off(pos, q, args.above), q)
    pt = f"p_tied={p_tied:.2f} " if p_tied is not None else ""
    print(f"[{n:3d}/{len(order)}] crossing {cid:3d} ({c['x']:5.0f},{c['y']:5.0f}) {pt}-> {decision.upper():4s}"
          f"  weld: {action:4s}  {time.time() - t0:4.1f}s")
    log.append({"id": cid, "p_tied": p_tied, "decision": decision, "weld": action})

total = time.time() - t_start
welded = sum(1 for l in log if l.get("weld") == "DONE")
tied = sum(1 for l in log if l.get("decision") == "tied")
print(f"\nchecked {len(log)} crossings in {total:.0f}s ({total / max(len(log), 1):.1f}s each): "
      f"{tied} already tied, {welded} welded")
json.dump(log, open(f"run_{time.strftime('%Y%m%d_%H%M%S')}.json", "w"), indent=1)
if cam is not None:
    cam.close()
    cv2.destroyAllWindows()
rob.close()
