"""Shared helpers: dataset paths, annotation loading and evaluation.

Evaluation follows the DeepPCB benchmark rule: a detection is a true positive
when it has the same class as a ground-truth box and IoU > 0.33. Each GT box
can be matched at most once (greedy, highest confidence first).
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEEPPCB = ROOT / "data" / "DeepPCB" / "PCBData"
YOLO_DIR = ROOT / "data" / "yolo"
RESULTS = ROOT / "results"

# DeepPCB type ids are 1..6; we use 0..5 everywhere in this repo.
CLASSES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
IOU_THR = 0.33


def read_split(name):
    """Return a list of (test_img, template_img, label_txt) paths for 'trainval' or 'test'."""
    items = []
    for line in (DEEPPCB / f"{name}.txt").read_text().split("\n"):
        if not line.strip():
            continue
        img, lbl = line.split()
        stem = DEEPPCB / img[: -len(".jpg")]
        items.append((Path(f"{stem}_test.jpg"), Path(f"{stem}_temp.jpg"), DEEPPCB / lbl))
    return items


def read_labels(path):
    """Read 'x1 y1 x2 y2 type' lines -> array (N, 5) with class id 0..5."""
    rows = []
    for line in Path(path).read_text().split("\n"):
        parts = line.replace(",", " ").split()
        if len(parts) == 5:
            x1, y1, x2, y2, t = map(int, parts)
            rows.append([x1, y1, x2, y2, t - 1])
    return np.array(rows, dtype=float).reshape(-1, 5)


def iou(box, boxes):
    """IoU between one box (4,) and many boxes (N, 4)."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (a + b - inter + 1e-9)


def match(dets, gts, class_aware=True):
    """Count TP/FP/FN for one image.

    dets: (M, 6) x1,y1,x2,y2,conf,cls   gts: (N, 5) x1,y1,x2,y2,cls
    Returns per-class arrays tp, fp, fn of length len(CLASSES).
    """
    k = len(CLASSES)
    tp, fp, fn = np.zeros(k), np.zeros(k), np.zeros(k)
    used = np.zeros(len(gts), bool)
    for d in dets[np.argsort(-dets[:, 4])] if len(dets) else []:
        c = int(d[5])
        cand = ~used if not class_aware else (~used & (gts[:, 4] == c))
        ok = False
        if cand.any():
            ious = iou(d[:4], gts[:, :4])
            ious[~cand] = 0
            j = int(np.argmax(ious))
            if ious[j] > IOU_THR:
                used[j] = True
                ok = True
        if ok:
            tp[c] += 1
        else:
            fp[c] += 1
    for g in gts[~used]:
        fn[int(g[4])] += 1
    return tp, fp, fn


def summarize(tp, fp, fn):
    """Precision / recall / F1 per class and overall (micro-average)."""
    rows = {}
    for i, name in enumerate(CLASSES + ["all"]):
        t, f, n = (tp[i], fp[i], fn[i]) if name != "all" else (tp.sum(), fp.sum(), fn.sum())
        p = t / (t + f) if t + f else 0.0
        r = t / (t + n) if t + n else 0.0
        rows[name] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                      "tp": int(t), "fp": int(f), "fn": int(n)}
    return rows
