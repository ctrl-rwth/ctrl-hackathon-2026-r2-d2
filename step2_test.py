"""
STEP 2 test: connect to RebarServer, check reachability of all crossings, visit a few.

    python step2_test.py                 # virtual controller on this PC
    python step2_test.py --ip 192.168.125.1 --visit 3     # later: real robot
"""
import argparse
import time

from abb_client import AbbClient, load_crossings, torch_pose

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="127.0.0.1")
ap.add_argument("--port", type=int, default=1025)
ap.add_argument("--visit", type=int, default=5, help="how many reachable top crossings to visit")
args = ap.parse_args()

rob = AbbClient(args.ip, args.port)
print("ping:", rob.ping())
print("current TCP in wobjCage:", rob.current_pos())

crossings = load_crossings("crossings.csv")
top = [c for c in crossings if c["layer"] == "top"]

reach = []
for c in top:
    pos, q = torch_pose(c)
    if rob.reachable(pos, q):
        reach.append(c)
print(f"reachable top crossings: {len(reach)}/{len(top)}")

for c in reach[: args.visit]:
    pos, q = torch_pose(c)
    t0 = time.time()
    r = rob.visit(pos, q)
    print(f"crossing {int(c['id']):3d} at ({c['x']:.0f},{c['y']:.0f},{c['z']:.0f}) -> {r}  {time.time() - t0:.1f}s")

rob.close()
