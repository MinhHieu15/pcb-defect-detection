# PCB Defect Detection: Classical OpenCV vs YOLOv8

Finding and classifying defects on bare printed circuit boards using the public
[DeepPCB](https://github.com/tangsanli5201/DeepPCB) dataset. Two approaches are
built and scored with the same evaluation code on the same 500 test images:

1. **Classical pipeline (OpenCV)**: template differencing, morphology and a
   rule-based classifier that looks at how the local copper topology changes.
2. **Deep learning (YOLOv8n)**: a COCO-pretrained detector fine-tuned on the
   tested images only (no template).

![comparison](results/comparison.png)

## Results (DeepPCB test split, 500 images, 3,140 defects)

Scoring follows the DeepPCB benchmark rule: a detection is correct if it has the
right class and IoU > 0.33 with a ground-truth box.

| Method | Precision | Recall | F1 | F1, class-agnostic | Speed |
|---|---|---|---|---|---|
| OpenCV baseline | 0.713 | 0.739 | 0.725 | 0.814 | 15 ms/img (CPU) |
| YOLOv8n | **0.887** | **0.970** | **0.927** | **0.933** | 33 ms/img (RTX 3050 Laptop) |

YOLOv8n on the test split: **mAP50 = 0.964**, mAP50-95 = 0.620.

Per-class F1:

| Class | OpenCV | YOLOv8n |
|---|---|---|
| open | 0.680 | **0.955** |
| short | **0.876** | 0.860 |
| mousebite | 0.459 | **0.936** |
| spur | 0.732 | **0.948** |
| spurious copper | 0.881 | **0.944** |
| pin-hole | 0.778 | **0.908** |

Full tables: [results/metrics.md](results/metrics.md). Training curves:
[results/yolo_training_curves.png](results/yolo_training_curves.png).

## What the comparison shows

- **Finding defects vs naming them.** Ignoring the class, the classical pipeline
  finds most defects (class-agnostic F1 0.81). Its weak point is the
  hand-written classification rules: mousebite and pin-hole are often confused
  with other "missing copper" types, because a small notch and a small hole can
  produce the same local topology change.
- **Registration noise.** Template differencing depends on perfect alignment.
  A 1-2 px shift leaves thin slivers along every track; a 5x5 opening removes
  them but also erases very small real defects, which costs recall.
- **YOLOv8n learns both steps from data** and does not need the template image
  at all, which matters in practice because a clean, aligned golden board is
  not always available. The only class where the classical method is slightly
  better is *short*, where the rule "two copper parts merged into one" is
  very reliable.
- **Cost.** The classical method needs no training data and runs on a CPU.
  YOLOv8n needed ~20 min of training on a 4 GB laptop GPU and 900 labelled images.

## Method details

### Classical pipeline ([src/opencv_baseline.py](src/opencv_baseline.py))
1. Copper masks of the tested and template images (copper is dark).
2. `missing = template & ~test`, `extra = test & ~template`.
3. Opening (5x5 ellipse) removes registration slivers, closing (7x7) merges
   fragments of one defect, blobs under 20 px are dropped.
4. Each blob is classified by comparing the template and tested patch around it:

   | Copper change | Local topology change | Class |
   |---|---|---|
   | missing | more copper parts | open |
   | missing | more enclosed holes | pin-hole |
   | missing | no change | mousebite |
   | extra | fewer copper parts | short |
   | extra | more copper parts | spurious copper |
   | extra | no change | spur |

Parameters (kernel size, minimum area, box padding, patch margin) were chosen by
a grid search on the **trainval** split only (`python src/evaluate.py --tune`);
the test split was not used for tuning.

### YOLOv8n ([src/train_yolo.py](src/train_yolo.py))
- Official trainval split (1,000 images) cut into 900 train / 100 val (seed 0);
  the official 500-image test split is held out.
- 640x640, 60 epochs, batch 8, flips + mosaic, colour augmentation off
  (images are binarized).
- Trained weights: [weights/yolov8n_deeppcb.pt](weights/yolov8n_deeppcb.pt) (6 MB).

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/DeepPCB

cd src
python prepare_yolo.py                     # DeepPCB -> YOLO format
python evaluate.py --tune                  # pick OpenCV params on trainval
python train_yolo.py                       # fine-tune YOLOv8n
python evaluate.py --weights ../weights/yolov8n_deeppcb.pt
python visualize.py --weights ../weights/yolov8n_deeppcb.pt
```

## Limitations and next steps
- The evaluation script is a re-implementation of the DeepPCB rule (the official
  script needs Python 2.7), so numbers are close to but not guaranteed identical
  to the official ones.
- Speed for YOLOv8n is single-image `predict` on Windows, including pre- and
  post-processing; batched or TensorRT inference would be much faster.
- Next: feed the template as a second input channel to the detector, try
  super-resolution for tiny defects, and test on real (non-synthetic) defects.

## Second experiment: anomaly detection on assembled boards (VisA)
[visa_patchcore/](visa_patchcore/README.md) covers a different problem: deciding whether an assembled TP4056 board (VisA PCB4) is good or defective, using PatchCore built from good boards only. The reported results are image AUROC 0.993, with 97 / 100 defective boards caught and 3 / 101 false alarms. The code for that run is not in this repository yet, so those numbers cannot be reproduced from here.

![VisA PCB4 input and output](visa_patchcore/figures/io.png)

## Dataset
DeepPCB, MIT License. Tang et al., *Online PCB Defect Detector on a New PCB
Defect Dataset*, arXiv:1902.06197, 2019.
