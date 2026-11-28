"""Fine-tune YOLOv8n (COCO-pretrained) on DeepPCB.

Settings are chosen to fit a 4 GB laptop GPU (RTX 3050).
Flip augmentation is fine for PCB defects; colour (HSV) augmentation is
turned off because the images are already binarized.
"""
import argparse

from ultralytics import YOLO

from common import ROOT, YOLO_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(YOLO_DIR / "deeppcb.yaml"),
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        hsv_h=0, hsv_s=0, hsv_v=0, fliplr=0.5, flipud=0.5, mosaic=1.0,
        project=str(ROOT / "runs"), name="yolov8n_deeppcb", exist_ok=True,
        seed=0, workers=2, plots=True,
    )


if __name__ == "__main__":
    main()
