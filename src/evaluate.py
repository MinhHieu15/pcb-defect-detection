"""Compare the OpenCV baseline and YOLOv8 on the DeepPCB test split (500 images).

Both methods are scored by the same code (common.match): same class + IoU > 0.33.
We report per-class precision / recall / F1, a class-agnostic score
(was the defect found at all, whatever its type) and speed.

  python src/evaluate.py --tune              # pick OpenCV params on trainval only
  python src/evaluate.py --weights runs/yolov8n_deeppcb/weights/best.pt
"""
import argparse
import itertools
import json
import time

import cv2
import numpy as np

import opencv_baseline
from common import CLASSES, RESULTS, read_labels, read_split, summarize, match


def score(pred_fn, items):
    k = len(CLASSES)
    acc = {m: [np.zeros(k), np.zeros(k), np.zeros(k)] for m in ("class", "agnostic")}
    times = []
    for test_img, temp_img, lbl in items:
        test = cv2.imread(str(test_img), cv2.IMREAD_GRAYSCALE)
        temp = cv2.imread(str(temp_img), cv2.IMREAD_GRAYSCALE)
        gts = read_labels(lbl)
        t0 = time.perf_counter()
        dets = pred_fn(test_img, test, temp)
        times.append(time.perf_counter() - t0)
        for mode, aware in (("class", True), ("agnostic", False)):
            for a, b in zip(acc[mode], match(dets, gts, class_aware=aware)):
                a += b
    out = {m: summarize(*acc[m]) for m in acc}
    out["ms_per_image"] = 1000 * float(np.mean(times[5:] if len(times) > 10 else times))
    return out


def opencv_fn(params):
    return lambda _path, test, temp: opencv_baseline.detect(test, temp, **params)


def yolo_fn(weights, conf):
    from ultralytics import YOLO
    model = YOLO(weights)

    def run(path, _test, _temp):
        r = model.predict(str(path), imgsz=640, conf=conf, verbose=False)[0]
        b = r.boxes
        return np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                               b.cls.cpu().numpy()[:, None]], axis=1)
    return run


def tune():
    items = read_split("trainval")
    best = None
    grid = itertools.product([4, 5, 6], [10, 20], [4, 8], [8, 16])
    for open_k, min_area, pad, margin in grid:
        p = {"min_area": min_area, "pad": pad, "margin": margin, "open_k": open_k}
        f1 = score(opencv_fn(p), items)["class"]["all"]["f1"]
        print(p, f"F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, p)
    print("best on trainval:", best)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "opencv_params.json").write_text(json.dumps(best[1], indent=2))


def table(name, res):
    lines = [f"### {name}", "", "| class | precision | recall | F1 |", "|---|---|---|---|"]
    for c, v in res["class"].items():
        lines.append(f"| {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |")
    a = res["agnostic"]["all"]
    lines += ["", f"Class-agnostic (defect found, any type): P={a['precision']:.3f} "
              f"R={a['recall']:.3f} F1={a['f1']:.3f}", f"Speed: {res['ms_per_image']:.1f} ms/image", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    if args.tune:
        return tune()

    items = read_split("test")
    pfile = RESULTS / "opencv_params.json"
    params = json.loads(pfile.read_text()) if pfile.exists() else opencv_baseline.DEFAULTS
    results = {"opencv": score(opencv_fn(params), items)}
    if args.weights:
        results["yolov8n"] = score(yolo_fn(args.weights, args.conf), items)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2))
    md = [f"# Test split results ({len(items)} images, IoU > 0.33)", ""]
    md.append(table(f"OpenCV baseline {params}", results["opencv"]))
    if "yolov8n" in results:
        md.append(table(f"YOLOv8n (conf={args.conf})", results["yolov8n"]))
    (RESULTS / "metrics.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
