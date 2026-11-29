"""Shared feature extraction for the tied/open classifier (used by step4b_train.py and step5_run.py)."""
import cv2
import numpy as np

S = 128                                   # crops are resized to S x S


def hog(gray, cell=16, bins=9):
    """Histogram of oriented gradients (numpy version, works with any OpenCV version)."""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    b = np.minimum((ang / (180.0 / bins)).astype(int), bins - 1)
    n = g.shape[0] // cell
    H = np.zeros((n, n, bins), np.float32)
    for i in range(n):
        for j in range(n):
            sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            H[i, j] = np.bincount(b[sl].ravel(), weights=mag[sl].ravel(), minlength=bins)
    out = []
    for i in range(n - 1):                       # 2x2-cell blocks, L2-Hys normalised
        for j in range(n - 1):
            v = H[i:i + 2, j:j + 2].ravel()
            v = v / (np.linalg.norm(v) + 1e-6)
            v = np.minimum(v, 0.2)
            out.append(v / (np.linalg.norm(v) + 1e-6))
    return np.concatenate(out)


# ------------------------------------------------------------------ features
def features(bgr, depth_mm=None):
    img = cv2.resize(bgr, (S, S), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)   # lighting-robust
    f = [hog(gray)]

    # edge density in the centre vs. the whole crop (tie wire = many small edges at the crossing)
    edges = cv2.Canny(gray, 60, 160) > 0
    c0, c1 = S // 4, 3 * S // 4
    f.append([edges.mean(), edges[c0:c1, c0:c1].mean(), edges[S // 3:2 * S // 3, S // 3:2 * S // 3].mean()])

    # gradient orientation histogram (bars = 2 main directions, wire = all directions)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    h, _ = np.histogram(ang[c0:c1, c0:c1] % 180, bins=18, range=(0, 180), weights=mag[c0:c1, c0:c1])
    h = np.sort(h / (h.sum() + 1e-6))[::-1]           # sorted -> rotation invariant
    f.append(h)

    # colour: tie wire is often darker / different tint than the rebar
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for ch in range(3):
        v = hsv[c0:c1, c0:c1, ch].astype(np.float32)
        f.append([v.mean() / 255, v.std() / 255])

    # depth: wire sits on top of the bars -> extra height variation at the crossing
    if depth_mm is not None:
        d = cv2.resize(depth_mm, (S, S), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        dc = d[c0:c1, c0:c1]
        v = dc[dc > 0]
        if v.size > 30:
            near = np.percentile(v, 5)
            f.append([(v < near + 15).mean(), (v < near + 30).mean(), np.std(np.clip(v, near, near + 60)) / 60,
                      (dc > 0).mean()])
        else:
            f.append([0, 0, 0, 0])
    else:
        f.append([0, 0, 0, 0])
    return np.concatenate([np.ravel(x) for x in f]).astype(np.float32)


