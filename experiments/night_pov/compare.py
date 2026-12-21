"""Usage: python compare.py best.pt path/to/timestamped_jpegs results.json"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

torch.set_num_threads(4)
cv2.setNumThreads(1)
model = YOLO(sys.argv[1])
lut = np.rint((np.arange(256) / 255) ** 0.7 * 255).astype("uint8")
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def enhance(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


rows = []
for path in sorted(Path(sys.argv[2]).glob("*.jpg")):
    im = cv2.imread(str(path))
    gamma = cv2.LUT(im, lut)
    inputs = [im, enhance(im), gamma, enhance(gamma)]
    preds = model.predict(
        inputs, imgsz=640, conf=0.01, iou=0.5, rect=True, verbose=False, device="cpu"
    )
    rows.append([path.name, [p.boxes.data.tolist() for p in preds]])
    if len(rows) % 25 == 0:
        print(sys.argv[2], len(rows), flush=True)
json.dump(rows, open(sys.argv[3], "w"))
