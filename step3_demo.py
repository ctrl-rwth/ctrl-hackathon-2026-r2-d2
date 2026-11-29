"""
STEP 3/5 demo - real or virtual robot. Torch keeps the orientation you TAUGHT ("straight up"),
starts at the crossing you touched (col 4, row 3 = x500 y400) and always moves to the nearest
next crossing.

    python step3_demo.py --ip 192.168.125.1 --check                     # only count reachable
    python step3_demo.py --ip 192.168.125.1 --max 3 --above 50          # hover 5 cm above 3 crossings
    python step3_demo.py --ip 192.168.125.1 --max 5 --above 15
    python step3_demo.py --ip 192.168.125.1 --max 5 --circle --above 10 # weld circles, 1 cm extra gap
    python step3_demo.py --ip 192.168.125.1 --circle                    # all reachable, weld circles

--cage X Y Z  cage corner in robot base coordinates (default: from your jog readings)
--start C,R   first crossing (col along the long side, row along the short side, counted from the
              cage corner = drawing origin)
"""
import argparse
import time

import numpy as np

from abb_client import AbbClient, back_off, load_crossings, taught_pose

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="192.168.125.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--cage", type=float, nargs=3, default=[200.2, -539.3, -158.3], metavar=("X", "Y", "Z"))
ap.add_argument("--start", default="4,3")
ap.add_argument("--check", action="store_true", help="only check reach, do not move")
ap.add_argument("--max", type=int, default=0, help="visit at most this many (0 = all)")
ap.add_argument("--above", type=float, default=0.0, help="stop this many mm above the crossing")
ap.add_argument("--circle", action="store_true", help="weld circle instead of touch")
args = ap.parse_args()

rob = AbbClient(args.ip, args.port, timeout=180)
print("ping:", rob.ping())
print("set cage:", rob.set_cage(tuple(args.cage)))

top = [c for c in load_crossings("crossings.csv") if c["layer"] == "top"]
col, row = map(int, args.start.split(","))
start = min(top, key=lambda c: np.hypot(c["x"] - (100 + 100 * col), c["y"] - (100 + 100 * row)))

# check the start crossing first: its arm posture becomes the reference for all others
by_dist = sorted(top, key=lambda c: np.hypot(c["x"] - start["x"], c["y"] - start["y"]))
reach = []
for c in by_dist:
    pos, q = taught_pose(c)
    if rob.reachable(pos, q):
        reach.append(c)
print(f"reachable top crossings: {len(reach)}/{len(top)}  (start: crossing {int(start['id'])} "
      f"at x={start['x']:.0f} y={start['y']:.0f}, {'reachable' if start in reach else 'NOT reachable'})")
with open("demo_reachable.txt", "w") as f:
    f.write(" ".join(str(int(c["id"])) for c in reach))

# nearest-neighbour tour from the start crossing
order, left = [], list(reach)
cur = start if start in left else (left[0] if left else None)
while cur is not None:
    order.append(cur)
    left.remove(cur)
    cur = min(left, key=lambda c: np.hypot(c["x"] - cur["x"], c["y"] - cur["y"])) if left else None
if args.max:
    order = order[: args.max]

if not args.check:
    t_start, done, failed = time.time(), 0, []
    for n, c in enumerate(order, 1):
        pos, q = taught_pose(c)
        pos = back_off(pos, q, args.above)
        t0 = time.time()
        try:
            res = rob.weld_circle(pos, q) if args.circle else rob.visit(pos, q)
        except TimeoutError:
            print(f"[{n}] crossing {int(c['id'])}: robot did not answer -> it stopped. "
                  f"Check the FlexPendant event log (collision / safety stop?).")
            break
        done += res == "DONE"
        if res != "DONE":
            failed.append(int(c["id"]))
        print(f"[{n:3d}/{len(order)}] crossing {int(c['id']):3d} ({c['x']:5.0f},{c['y']:5.0f}) "
              f"-> {res:4s} {time.time() - t0:4.1f}s")
    total = time.time() - t_start
    print(f"\ndone {done}/{len(order)} in {total:.0f}s ({total / max(done, 1):.1f}s per crossing)")
    if failed:
        print("failed:", failed)
rob.close()
