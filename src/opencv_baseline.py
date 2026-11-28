"""Classical OpenCV baseline: template differencing + rule-based defect classification.

Pipeline for one (test, template) pair, both already aligned and binarized:
  1. copper masks (copper is dark in DeepPCB images)
  2. missing copper = template & ~test,  extra copper = test & ~template
  3. morphological opening removes thin registration noise, closing merges
     fragments of the same defect, small blobs are dropped
  4. each remaining blob is a defect candidate; its class comes from how the
     local topology changes between template and test:
       missing copper: more copper parts  -> open
                       more holes         -> pin-hole
                       otherwise          -> mousebite
       extra copper:   fewer copper parts -> short
                       more copper parts  -> spurious copper
                       otherwise          -> spur
"""
import cv2
import numpy as np

from common import CLASSES

OPEN, SHORT, MOUSEBITE, SPUR, COPPER, PINHOLE = range(len(CLASSES))

DEFAULTS = {"min_area": 20, "pad": 6, "margin": 12, "open_k": 5}
K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def copper_mask(gray):
    return (gray < 128).astype(np.uint8)


def n_parts(mask):
    """Number of 8-connected foreground components."""
    return cv2.connectedComponents(mask, connectivity=8)[0] - 1


def n_holes(copper):
    """Background regions fully enclosed by copper (4-connected, not touching the border)."""
    n, lab = cv2.connectedComponents(1 - copper, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    return sum(1 for i in range(1, n) if i not in border)


def classify(test_c, temp_c, box, missing, margin):
    h, w = test_c.shape
    x1, y1, x2, y2 = box
    xa, ya = max(0, x1 - margin), max(0, y1 - margin)
    xb, yb = min(w, x2 + margin), min(h, y2 + margin)
    pt, pr = test_c[ya:yb, xa:xb], temp_c[ya:yb, xa:xb]
    d_parts = n_parts(pt) - n_parts(pr)
    if missing:
        if d_parts > 0:
            return OPEN
        if n_holes(pt) > n_holes(pr):
            return PINHOLE
        return MOUSEBITE
    if d_parts < 0:
        return SHORT
    if d_parts > 0:
        return COPPER
    return SPUR


def detect(test_gray, temp_gray, min_area=20, pad=6, margin=12, open_k=5):
    """Return detections as array (N, 6): x1, y1, x2, y2, confidence, class."""
    test_c, temp_c = copper_mask(test_gray), copper_mask(temp_gray)
    h, w = test_c.shape
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    out = []
    for missing, diff in ((True, temp_c & (1 - test_c)), (False, test_c & (1 - temp_c))):
        # opening removes thin slivers left by 1-2 px misregistration along tracks
        diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, k_open)
        diff = cv2.morphologyEx(diff, cv2.MORPH_CLOSE, K7)
        n, _, stats, _ = cv2.connectedComponentsWithStats(diff, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < min_area:
                continue
            box = (max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad))
            cls = classify(test_c, temp_c, (x, y, x + bw, y + bh), missing, margin)
            conf = float(min(1.0, area / 200.0))  # bigger blob -> more confident
            out.append([*box, conf, cls])
    return np.array(out, dtype=float).reshape(-1, 6)
