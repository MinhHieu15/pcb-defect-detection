# PCB anomaly detection on VisA PCB4 (PatchCore)

A second PCB experiment, separate from the DeepPCB comparison in the main README. Here the question is different:
- **Main README (DeepPCB):** find and name defects on bare boards, by comparing each board with a template.
- **This folder (VisA PCB4):** decide whether an assembled board is good or defective, and show where the defect is, after learning from good boards only.

> **Status:** the figures and numbers below come from an earlier run. The PatchCore code for that run is **not in this repository yet**, so the results cannot be reproduced from here.

![Data](figures/data.png)

## Data
[VisA](https://github.com/amazon-science/spot-diff), subset PCB4: photos of a TP4056 charger board, 1358 × 1104 px, with hand-drawn defect masks.

| Split | Photos |
|---|---|
| Training: build the memory bank | 814 good |
| Training: set the threshold | 90 good |
| Test (official split) | 101 good + 100 defective |

The test set has 7 defect types: missing, wrong place, extra, damage, dirt, scratch and burnt. `samples/` holds one good photo and one sheet of defect examples for each of the four VisA PCB subsets (PCB1–PCB4).

## Method
PatchCore (Roth et al., CVPR 2022), written from scratch in PyTorch. No network weights are trained: "training" only chooses which patches of good boards to remember.

1. Resize each photo to 256, take the 224 × 224 centre crop and normalise the colours.
2. A WideResNet-50 pretrained on ImageNet turns each photo into 28 × 28 patch feature vectors.
3. From the 638,176 patches of the 814 good photos, keep the most different 1 % (6,381) as the memory bank.
4. Score the 90 held-out good photos and take the 99th percentile as the threshold: 1.07.
5. For a new photo, score every patch by its distance to the nearest patch in the bank. The image score is the highest patch score. Above 1.07 the board is DEFECT, and the areas above the threshold get a box.

![Input and output](figures/io.png)

## Results reported for the test split
| | Run 1 | 3 runs with different random splits |
|---|---|---|
| Image AUROC | 0.993 | 0.992–0.995 |
| Defective boards caught | 97 / 100 | 96–97 |
| False alarms on good boards | 3 / 101 | 3–4 |

- **By defect type (run 1):** missing 30/33, wrong place 13/13, extra 30/30, damage 21/21, dirt 42/42, scratch 17/17, burnt 8/8. One photo can have several defect types.
- **Speed:** 13.5 ms per photo on an RTX 3050 laptop GPU.
- **Pixel AUROC:** 0.975, but the plain background makes it look better than it is.
- **Test size:** with 201 test photos, one photo is 1 % of recall, so 96 against 97 caught is not a real difference.

![Score histogram](figures/hist.png)

## Where it fails
- **3 misses:** all three are tiny missing parts. At 224 × 224 such a part is about 5 × 8 px, smaller than one 8 × 8 patch, so its signal is diluted. The same 3 photos are missed in every run.
- **3 false alarms:** rare board variants (a gold USB connector, a different chip marking, an extra "HW-168" print). These are real differences but not defects.

![Errors](figures/errors.png)

## New photos
- **Four photos the model never saw:**
  - a good board scores 0.94 (OK);
  - a defective test board scores 1.24;
  - a board with a capacitor erased by OpenCV inpainting scores 1.35;
  - a board with an LED erased scores 1.07, right at the threshold, because the LED is only a few pixels at 224 × 224.

  ![New photos](figures/new_images.png)

- **Photos from the internet:** the board is cut out of the white background with a threshold and morphology, then placed on a dark background at the training size.
  - A TP4056 board with two extra protection chips scores 1.79.
  - An Arduino Nano scores 2.59.

  The model answers "is this the board I learned?". A new board type needs a few hundred good photos from the same camera.

  ![Internet photos](figures/web.png)

## Next steps
- Add the PatchCore code and the evaluation script, so the numbers above can be reproduced.
- Run at a higher resolution, or in tiles, to catch tiny missing parts.
- Add photos of each board variant to the good set.
- Add a defect-type classifier.

## Sources and licenses
- **VisA:** Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022, CC BY 4.0. Covers the photos in `samples/` and the board photos in all figures.
- **PatchCore:** Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022.
- **`figures/web.png`** uses two photos from Wikimedia Commons: "TP4056 board P1089956" by -stk (CC BY-SA 4.0) and "Arduino Nano" by David Mellis (CC BY 2.0). Because of the CC BY-SA source, that figure is shared under CC BY-SA 4.0.
