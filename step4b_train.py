"""
STEP 4b - Can the camera tell TIED from OPEN?  Train + honestly test a classifier on dataset/.

    pip install scikit-learn joblib
    python step4b_train.py

What it does
  1. loads dataset/tied/*_crop.png and dataset/open/*_crop.png (+ the matching depth crop)
  2. makes an overview picture of all crops (dataset_overview.png) -> check your labels by eye
  3. 5-fold cross-validation: trains on 80 %, tests on the other 20 %, five times
     (training images are augmented by rotating/flipping; test images never are)
  4. prints accuracy + confusion matrix, saves the misclassified crops in misclassified.png
  5. trains the final model on everything -> tie_classifier.joblib (used by the robot later)
"""
import glob
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import os

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tie_features import S, features


def augment(bgr, depth):
    out = []
    for k in range(4):
        b = np.rot90(bgr, k).copy()
        d = np.rot90(depth, k).copy() if depth is not None else None
        out.append((b, d))
        out.append((np.fliplr(b).copy(), np.fliplr(d).copy() if d is not None else None))
    return out


# ------------------------------------------------------------------ data
def load():
    items = []
    for label, y in (("open", 0), ("tied", 1)):
        for crop_path in sorted(glob.glob(os.path.join("dataset", label, "*_crop.png"))):
            base = crop_path[:-len("_crop.png")]
            bgr = cv2.imread(crop_path)
            depth = None
            full_depth = cv2.imread(base + "_depth.png", cv2.IMREAD_UNCHANGED)
            full_color = cv2.imread(base + "_color.png")
            if full_depth is not None and full_color is not None:
                H, W = full_depth.shape
                bs = bgr.shape[0]
                x0, y0 = W // 2 - bs // 2, H // 2 - bs // 2
                depth = full_depth[y0:y0 + bs, x0:x0 + bs]
            items.append({"path": crop_path, "y": y, "bgr": bgr, "depth": depth})
    return items


def overview(items, path, title_fn=None, per_row=12, size=96):
    rows = []
    for label, y in (("TIED", 1), ("OPEN", 0)):
        imgs = [cv2.resize(it["bgr"], (size, size)) for it in items if it["y"] == y]
        if not imgs:
            continue
        hdr = np.full((28, per_row * size, 3), 40, np.uint8)
        cv2.putText(hdr, f"{label} ({len(imgs)})", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        rows.append(hdr)
        while len(imgs) % per_row:
            imgs.append(np.zeros((size, size, 3), np.uint8))
        for r in range(0, len(imgs), per_row):
            rows.append(np.hstack(imgs[r:r + per_row]))
    if rows:
        cv2.imwrite(path, np.vstack(rows))


# ------------------------------------------------------------------ main
items = load()
y = np.array([it["y"] for it in items])
print(f"loaded {len(items)} crops: tied {int(y.sum())}, open {int((y == 0).sum())}")
if len(items) < 10 or y.sum() < 5 or (y == 0).sum() < 5:
    raise SystemExit("need at least 5 of each class")
overview(items, "dataset_overview.png")
print("wrote dataset_overview.png  <- open it and check every crop is in the right group")

models = {
    "SVM": lambda: make_pipeline(StandardScaler(), SVC(C=3, gamma="scale", probability=True, class_weight="balanced")),
    "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0),
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
results = {}
for name, make in models.items():
    pred = np.zeros(len(items), int)
    prob = np.zeros(len(items))
    for tr, te in skf.split(np.zeros(len(y)), y):
        Xtr, ytr = [], []
        for i in tr:
            for b, d in augment(items[i]["bgr"], items[i]["depth"]):
                Xtr.append(features(b, d))
                ytr.append(y[i])
        m = make().fit(np.array(Xtr), np.array(ytr))
        Xte = np.array([features(items[i]["bgr"], items[i]["depth"]) for i in te])
        prob[te] = m.predict_proba(Xte)[:, 1]
        pred[te] = (prob[te] >= 0.5).astype(int)
    acc = (pred == y).mean()
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    results[name] = (acc, pred, prob)
    print(f"\n{name:12s} accuracy on unseen images: {acc * 100:.1f} %")
    print(f"               predicted:  tied  open")
    print(f"   really tied            {tp:5d} {fn:5d}   <- {fn} tied crossings called open (would get welded twice)")
    print(f"   really open            {fp:5d} {tn:5d}   <- {fp} OPEN crossings MISSED (would stay unwelded)")

best = max(results, key=lambda k: results[k][0])
acc, pred, prob = results[best]
print(f"\nbest: {best} ({acc * 100:.1f} %)")

wrong = [dict(items[i], y=y[i]) for i in np.where(pred != y)[0]]
if wrong:
    print("misclassified:")
    for i in np.where(pred != y)[0]:
        print(f"   {items[i]['path']}  labelled {'tied' if y[i] else 'open'}, "
              f"model says tied with p={prob[i]:.2f}")
    overview(wrong, "misclassified.png")
    print("wrote misclassified.png (grouped by their TRUE label)")

# final model on all data
X, Y = [], []
for it in items:
    for b, d in augment(it["bgr"], it["depth"]):
        X.append(features(b, d))
        Y.append(it["y"])
final = models[best]().fit(np.array(X), np.array(Y))
joblib.dump({"model": final, "name": best, "cv_accuracy": acc, "crop": items[0]["bgr"].shape[0]},
            "tie_classifier.joblib")
print("saved tie_classifier.joblib")
