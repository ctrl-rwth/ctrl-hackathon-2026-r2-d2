"""
Find the crossing of the two top bars in a D405 depth image (aligned to colour).

The top bars are the nearest surfaces under the camera, so a depth threshold separates them from the
lower layer and the floor. Their centre lines are found with a Hough transform, grouped into two
directions, and the line of each direction closest to the image centre is intersected.
"""
import cv2
import numpy as np


def _skeleton(mask):
    skel = np.zeros_like(mask)
    el = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    m = mask.copy()
    while cv2.countNonZero(m):
        er = cv2.erode(m, el)
        skel |= cv2.subtract(m, cv2.dilate(er, el))
        m = er
    return skel


def find_crossing(depth_mm, expected=None, band=20, win=0.55, radius=None):
    """Return dict(ok, u, v, lines, mask).

    expected : pixel (u, v) where the crossing should be (default image centre)
    band     : keep surfaces within +-band mm of the depth measured AT the expected point
               (removes the torch in front and the lower layer / floor behind)
    win      : search window around the expected point, fraction of the image size
    """
    H, W = depth_mm.shape
    eu, ev = expected if expected is not None else (W / 2, H / 2)
    out = {"ok": False, "u": eu, "v": ev, "mask": None, "lines": []}
    # depth of the bars at the expected crossing
    r = 15
    patch = depth_mm[max(0, int(ev) - r):int(ev) + r, max(0, int(eu) - r):int(eu) + r].astype(np.float32)
    pv = patch[patch > 0]
    if pv.size < 30:
        return out
    ref = np.percentile(pv, 20)                       # top surface of the bars at the crossing
    if radius is not None:                            # small window: only the crossing near the expected spot
        hw = hh = int(max(35, radius))
    else:
        hw, hh = int(W * win / 2), int(H * win / 2)
    x0, x1 = max(0, int(eu) - hw), min(W, int(eu) + hw)
    y0, y1 = max(0, int(ev) - hh), min(H, int(ev) + hh)
    d = depth_mm[y0:y1, x0:x1].astype(np.float32)
    valid = (d > 0) & (d > ref - 60) & (d < ref + 150)   # drop the torch (much closer) and far background
    dd = np.where(valid, d, 1e5).astype(np.float32)
    # candidates for the cage top: locally the nearest surfaces
    lm = cv2.erode(dd, np.ones((1, 151), np.uint8))
    lm = cv2.erode(lm, np.ones((151, 1), np.uint8))
    cand = valid & (dd < lm + 25)
    vv_, uu_ = np.nonzero(cand)
    if vv_.size < 200:
        return out
    zz = d[vv_, uu_]
    keep = np.ones(zz.size, bool)
    for _ in range(4):                                # robust plane fit z = a*u + b*v + c (view may be tilted)
        A = np.stack([uu_[keep], vv_[keep], np.ones(keep.sum())], 1).astype(np.float64)
        coef, *_ = np.linalg.lstsq(A, zz[keep], rcond=None)
        res = zz - (coef[0] * uu_ + coef[1] * vv_ + coef[2])
        keep = np.abs(res) < 15
        if keep.sum() < 100:
            return out
    gv, gu = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    plane = coef[0] * gu + coef[1] * gv + coef[2]
    mask = (valid & (np.abs(d - plane) < 20)).astype(np.uint8) * 255    # top layer (both bar directions)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = mask
    out["mask"] = full
    skel = _skeleton(full)
    m = 10                                            # ignore skeleton along the window border
    border = np.zeros_like(skel)
    border[y0 + m:y1 - m, x0 + m:x1 - m] = 1
    skel = skel * border
    thr = max(30, int(min(hw, hh) * 0.35))
    for _ in range(3):                                # lower the threshold if one bar direction is missing
        lines = cv2.HoughLines(skel, 1, np.pi / 180, threshold=thr)
        if lines is not None and len(lines) >= 2:
            lines = lines[:400, 0, :]                 # (rho, theta), strongest first
            a = np.stack([np.cos(2 * lines[:, 1]), np.sin(2 * lines[:, 1])], 1)
            g1 = (a @ a[0]) > 0
            if not (g1.all() or (~g1).all()):
                break
        thr = int(thr * 0.6)
    else:
        return out
    ys, xs = np.nonzero(skel)
    P = np.stack([xs, ys], 1).astype(np.float32)
    best = []
    for g in (g1, ~g1):
        L = lines[g]
        dist = np.abs(L[:, 0] - (eu * np.cos(L[:, 1]) + ev * np.sin(L[:, 1])))
        rho, th = L[np.argmin(dist)]                  # the bar closest to the EXPECTED crossing
        if dist.min() > min(hw, hh) * 0.6:
            return out
        n = np.array([np.cos(th), np.sin(th)])
        near_pts = P[np.abs(P @ n - rho) < 6]
        if len(near_pts) < 20:
            return out
        vx, vy, x0f, y0f = cv2.fitLine(near_pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        nn = np.array([-vy, vx])
        best.append((float(nn @ [x0f, y0f]), float(np.arctan2(nn[1], nn[0]))))
    (r1, t1), (r2, t2) = best
    ang = abs(np.degrees(((t1 - t2) + np.pi / 2) % np.pi - np.pi / 2))
    if ang < 45:
        return out
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    u, vv = np.linalg.solve(A, [r1, r2])
    if np.hypot(u - eu, vv - ev) > (0.8 * radius if radius is not None else min(hw, hh)):
        return out
    out.update(ok=True, u=float(u), v=float(vv), lines=best)
    return out


def draw(color, res, expected=None, text=""):
    img = color.copy()
    H, W = img.shape[:2]
    for rho, th in res.get("lines", []):
        c, s = np.cos(th), np.sin(th)
        p0 = np.array([c * rho, s * rho])
        d = np.array([-s, c]) * 2000
        cv2.line(img, tuple((p0 - d).astype(int)), tuple((p0 + d).astype(int)), (255, 200, 0), 1)
    if expected is not None:
        cv2.drawMarker(img, (int(expected[0]), int(expected[1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 30, 2)
    if res.get("ok"):
        cv2.circle(img, (int(res["u"]), int(res["v"])), 8, (0, 255, 0), 2)
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return img
