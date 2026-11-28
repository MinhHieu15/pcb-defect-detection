"""Convert DeepPCB to YOLO format.

The official trainval split (1000 images) is cut into 900 train / 100 val.
The official test split (500 images) is kept untouched for the final comparison.
Only the *tested* image is given to YOLO; the template is not used.
"""
import random
import shutil

import cv2
import yaml

from common import CLASSES, YOLO_DIR, read_labels, read_split


def write(items, split):
    (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    for test_img, _, lbl in items:
        name = test_img.stem
        shutil.copy(test_img, YOLO_DIR / "images" / split / f"{name}.jpg")
        h, w = cv2.imread(str(test_img), cv2.IMREAD_GRAYSCALE).shape
        lines = []
        for x1, y1, x2, y2, c in read_labels(lbl):
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        (YOLO_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")


def main():
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    trainval = read_split("trainval")
    random.Random(0).shuffle(trainval)
    write(trainval[100:], "train")
    write(trainval[:100], "val")
    write(read_split("test"), "test")
    cfg = {"path": str(YOLO_DIR), "train": "images/train", "val": "images/val",
           "test": "images/test", "names": dict(enumerate(CLASSES))}
    (YOLO_DIR / "deeppcb.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("train", len(trainval) - 100, "val", 100, "test", len(read_split("test")))


if __name__ == "__main__":
    main()
