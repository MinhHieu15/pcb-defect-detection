"""Side-by-side figure: ground truth | OpenCV baseline | YOLOv8n on a few test images."""
import argparse
import json

import cv2
import matplotlib.pyplot as plt

import opencv_baseline
from common import CLASSES, RESULTS, read_labels, read_split
from evaluate import yolo_fn

COLORS = plt.cm.tab10.colors


def draw(ax, img, boxes, title, has_conf):
    ax.imshow(img, cmap="gray")
    for b in boxes:
        x1, y1, x2, y2 = b[:4]
        c = int(b[5] if has_conf else b[4])
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.5, color=COLORS[c]))
        ax.text(x1, y1 - 3, CLASSES[c], color=COLORS[c], fontsize=6)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    params = json.loads((RESULTS / "opencv_params.json").read_text())
    yolo = yolo_fn(args.weights, 0.25)
    items = read_split("test")[:: len(read_split("test")) // args.n][: args.n]
    fig, axes = plt.subplots(args.n, 3, figsize=(10, 3.4 * args.n))
    for row, (test_img, temp_img, lbl) in zip(axes, items):
        test = cv2.imread(str(test_img), cv2.IMREAD_GRAYSCALE)
        temp = cv2.imread(str(temp_img), cv2.IMREAD_GRAYSCALE)
        draw(row[0], test, read_labels(lbl), f"Ground truth ({test_img.stem})", False)
        draw(row[1], test, opencv_baseline.detect(test, temp, **params), "OpenCV baseline", True)
        draw(row[2], test, yolo(test_img, test, temp), "YOLOv8n", True)
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=130)
    print("saved", RESULTS / "comparison.png")


if __name__ == "__main__":
    main()
