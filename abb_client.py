"""
Python side of the RAPID socket server (RebarServer.mod) + torch orientation helper.
"""
import csv
import re
import socket
import time

import numpy as np


class AbbClient:
    def __init__(self, ip="127.0.0.1", port=1025, timeout=120):
        self.ip, self.port, self.timeout = ip, port, timeout
        self.s = socket.create_connection((ip, port), timeout=timeout)

    def _reconnect(self, wait=120):
        """The RAPID program was restarted (new socket): wait until it listens again and reconnect."""
        try:
            self.s.close()
        except OSError:
            pass
        print("   (connection lost - waiting for the robot program to listen again ...)")
        t_end = time.time() + wait
        while time.time() < t_end:
            try:
                self.s = socket.create_connection((self.ip, self.port), timeout=self.timeout)
                print("   (reconnected)")
                return
            except OSError:
                time.sleep(1)
        raise ConnectionError("robot program not reachable - is it running (PP at RebarMain, Start)?")

    def _ask(self, msg):
        if len(msg) > 80:
            raise ValueError(f"RAPID strings are max 80 chars, got {len(msg)}: {msg}")
        for attempt in range(2):
            try:
                self.s.sendall(msg.encode("ascii"))
                reply = self.s.recv(1024).decode("ascii").strip()
                if reply:
                    return reply
            except (ConnectionError, OSError) as e:
                if isinstance(e, TimeoutError) or isinstance(e, socket.timeout):
                    raise
            if attempt == 0 and msg[0] in "PCBFGWTXSUJZQ":   # safe to repeat (no motion)
                self._reconnect()
            else:
                raise ConnectionError(f"robot closed the connection during '{msg[:1]}' - check the pendant")
        raise ConnectionError("no reply from the robot")

    def ping(self):
        return self._ask("P")

    def current_pos(self):
        return self._ask("C")

    def home(self):
        return self._ask("H")

    def reachable(self, pos, quat):
        return self._ask("R;" + pose_str(pos, quat)) == "YES"

    def move(self, pos, quat):
        return self._ask("M;" + pose_str(pos, quat))

    def set_cage(self, pos, quat=(1, 0, 0, 0)):
        """Tell the robot where the cage frame is, in robot base coordinates."""
        return self._ask("W;" + pose_str(pos, quat))

    def visit(self, pos, quat):
        return self._ask("V;" + pose_str(pos, quat))

    def weld_circle(self, pos, quat):
        """Torch: approach, circle around the crossing, retract."""
        return self._ask("O;" + pose_str(pos, quat))

    def set_arc_radius(self, r):
        return self._ask(f"S;{r:.1f}")

    def set_arc_plane(self, plane):
        """1 = Y-Z (around the upper bar), 2 = X-Z (around the lower bar)."""
        return self._ask(f"J;{plane}")

    def set_side_tilt(self, deg):
        """X-Z arc: constant lean about cage X, + = nozzle towards cage +Y (robot's left)."""
        return self._ask(f"Z;{deg:.1f}")

    def set_arc_tilt(self, deg):
        return self._ask(f"U;{deg:.1f}")

    def weld_arc(self, pos, quat):
        """Torch: half circle around the upper bar (pos = point on the upper bar's axis)."""
        return self._ask("A;" + pose_str(pos, quat))

    def nudge(self, pos, quat):
        """Small straight camera move from the current pose (no re-planning / lift)."""
        return self._ask("N;" + pose_str(pos, quat))

    def look(self, pos, quat):
        """Move the camera look-point (tCam) to this pose."""
        return self._ask("K;" + pose_str(pos, quat))

    def set_torch_tool(self, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
        """Torch tool frame. Default = flange itself (used by the taught-pose method)."""
        return self._ask("X;" + pose_str(pos, quat))

    def set_cam_tool(self, pos, quat=(1, 0, 0, 0)):
        return self._ask("T;" + pose_str(pos, quat))

    def tip_in_base(self):
        """Torch tip position in robot base coordinates (wobj0)."""
        return nums(self._ask("B"))

    def flange_in_cage(self):
        """Flange position + orientation (w,x,y,z) in cage coordinates."""
        return np.array(nums(self._ask("F"))), np.array(nums(self._ask("G")))

    def close(self):
        try:
            self._ask("Q")
        except (ConnectionError, OSError):
            pass
        finally:
            self.s.close()


def nums(s):
    return [float(v) for v in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", s)]


def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_str(pos, quat):
    x, y, z = pos
    w, qx, qy, qz = quat
    return f"[[{x:.1f},{y:.1f},{z:.1f}],[{w:.5f},{qx:.5f},{qy:.5f},{qz:.5f}]]"


def mat_to_quat(R):
    """3x3 rotation matrix -> quaternion (w, x, y, z), ABB order."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quadrant_towards(c, robot_xy):
    """Pick the quadrant so the torch leans towards the robot (easier to reach)."""
    d = np.array([robot_xy[0] - c["x"], robot_xy[1] - c["y"], 0.0])
    a = np.array([c["ax"], c["ay"], c["az"]])
    b = np.array([c["bx"], c["by"], c["bz"]])
    return (1 if d @ a >= 0 else -1, 1 if d @ b >= 0 else -1)


# Torch orientation you taught on the real robot ("straight up" at crossing x500 y400, EX 171.39 EY -3.28
# EZ -176.73). Same orientation for every crossing -> no wrist twisting, bracket stays where you had it.
TAUGHT_Q = np.array([-0.03067, -0.02629, 0.99643, 0.07419])


def taught_pose(c):
    """Wire tip on TOP of the crossing (where you touched it), taught torch orientation."""
    return np.array([c["x"], c["y"], c["z"] + 12.0]), TAUGHT_Q


# nesseler's calibrated torch (module prc_project, tool_tGun): wire tip relative to the flange
TGUN_POS = np.array([-24.8862, 1.59206, 361.144])
TGUN_QUAT = np.array([0.9512251, -0.0035675506, 0.308475, 0.0011569201])


GROOVE = 5.0   # mm, weld point sits in the groove between the bars, this far into the quadrant


def torch_pose(c, tilt_deg=30.0, quadrant=(1, 1)):
    """Torch orientation for one crossing.

    The torch (tool Z axis) points INTO the crossing. It comes from the outside of the cage
    (along the crossing normal), tilted by `tilt_deg` towards one of the four quadrants between
    the two bars, so it looks along the diagonal into the corner where the bars touch.
    quadrant=(sa, sb) picks the quadrant: +-1 along bar a, +-1 along bar b.
    """
    n = np.array([c["nx"], c["ny"], c["nz"]], float)
    if c["layer"] == "bottom":
        n = -n                                   # bottom layer: come from below / outside
    a = np.array([c["ax"], c["ay"], c["az"]], float) * quadrant[0]
    b = np.array([c["bx"], c["by"], c["bz"]], float) * quadrant[1]
    diag = (a + b) / np.linalg.norm(a + b)
    t = np.radians(tilt_deg)
    torch_from = n * np.cos(t) + diag * np.sin(t)    # unit vector: crossing -> torch
    z = -torch_from                                  # tool Z points into the crossing
    x = np.cross(z, np.array([0, 0, 1.0])) if abs(z[2]) < 0.99 else np.cross(z, np.array([1.0, 0, 0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    pos = np.array([c["x"], c["y"], c["z"]], float) + diag * GROOVE + n * 2.0
    return pos, mat_to_quat(R)


def back_off(pos, quat, d):
    """Move a target d mm back along the torch axis (tool Z): a safety gap above the crossing."""
    return np.asarray(pos, float) - quat_to_mat(np.asarray(quat, float))[:, 2] * d


def load_crossings(path="crossings.csv"):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k not in ("layer", "bar_a", "bar_b"):
                r[k] = float(r[k])
    return rows
