"""
ONE-CLICK RUN - open this file in VS Code and press the Run button (top right).

Cage moved? -> first run relocate.py (camera finds the cage again, you confirm with Y).

Before pressing Run:
  - RAPID program running on the robot (PP at RebarMain, Start)
  - camera plugged in, robot clear of the cage
Change the settings below if needed, save (Ctrl+S), press Run.
Stop at any time with Ctrl+C in the terminal (and the e-stop on the robot).
"""
import os
import runpy
import sys

# =============================================================================================
#   MODE = "run"      -> fully automatic: look, decide tied/open, weld the open ones
#   MODE = "collect"  -> robot only looks, YOU press Y (tied) / N (open) in the camera window;
#                        images are saved in dataset_auto/ for retraining (step4b_train.py)
#   MODE = "test"     -> like "run" but only the first 3 crossings
#   MODE = "check"    -> camera looks, then the torch goes 50 mm ABOVE the weld spot and waits (Enter = next)
#   MODE = "find"     -> NO camera: torch goes 50 mm above the crossing it was TAUGHT on (fwd 5 / right 5)
#                        -> put tape on that crossing, then teach the camera on the taped crossing
# =============================================================================================
MODE = "run"

SETTINGS = {
    # --- robot connection
    "ip": "192.168.125.1",
    # --- which crossings
    "min_fwd": 3,          # first bar counted away from the robot
    "max_fwd": 7,          # last bar counted away from the robot
    "min_right": 3,        # first column counted from the robot's right side
    "skip_edge": 1,        # skip the outer ring of the cage
    "max": 0,              # stop after this many crossings (0 = all)
    # --- cage
    "scale_fwd": None,     # None = use the bar spacing measured by relocate.py / the teaching (taught.json)
    "auto_shift": False,   # (experimental, keep False)
    "weld_shift_fwd": 0,   # extra manual shift of the weld spot in bars (+ = away from the robot)
    "weld_shift_right": 0, # extra manual shift in bars (+ = left)
    # --- camera
    "cam": True,           # look first: position correction + tied/open
    "maxcorr": 10,         # largest camera correction, mm
    "thresh": 0.75,        # p_tied above this = tied  (0.75 for now: old classifier leans to "tied";
                           #  back to 0.5 after retraining with the robot images)
    "unsure": (0.6, 0.85), # in between -> extra viewpoints
    "views": 4,            # max. extra viewpoints when unsure
    "dry": False,          # True = only look and decide, never weld
    "confirm": True,      # True = you confirm each decision with Y / N
    # --- welding motion
    "arc": True,
    "plane": "xz",         # "xz" = around the lower bar at the edge of the upper bar, "yz" = over the upper bar
    "edge": 5,            # mm from the upper bar centre (xz)
    "edge_side": "right",
    "gap": 1,              # mm wire tip <-> steel
    "tilt": 30,            # lean along the arc, deg
    "side_tilt": 20,       # lean towards the crossing, deg (xz)
    "down": 57,
}

# ---------------------------------------------------------------------------------------------
if MODE == "collect":
    SETTINGS.update(dry=True, confirm=True)
elif MODE == "test":
    SETTINGS.update(max=3)
elif MODE == "check":
    SETTINGS.update(hover_check=True, max=5)
elif MODE == "find":
    SETTINGS.update(cam=False, hover_check=True, max=1, order="nearest", plane="yz")
elif MODE != "run":
    sys.exit(f'unknown MODE "{MODE}" - use "run", "collect", "test", "check" or "find"')
print(f"MODE: {MODE}")
os.chdir(os.path.dirname(os.path.abspath(__file__)))          # run from the rebar folder
argv = ["step6_run.py"]
for k, v in SETTINGS.items():
    if v is None:
        continue
    if isinstance(v, bool):
        if v:
            argv.append(f"--{k}")
    elif isinstance(v, (tuple, list)):
        argv += [f"--{k}"] + [str(x) for x in v]
    elif k == "max" and v == 0:
        continue
    else:
        argv += [f"--{k}", str(v)]
print("running:", " ".join(argv), "\n")
sys.argv = argv
runpy.run_path("step6_run.py", run_name="__main__")
