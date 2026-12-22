import csv
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

torch.set_num_threads(4)
cv2.setNumThreads(1)


def iou(a, b):
    x, y, u, v = a[:4]
    l, t, r, d = b
    inter = max(0, min(u, r) - max(x, l)) * max(0, min(v, d) - max(y, t))
    return inter / ((u - x) * (v - y) + (r - l) * (d - t) - inter)


with open("comparison.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["model", "image", "positive", "predictions", "best_IoU", "max_score"])
    for tag, model in zip(["B0", "B1"], sys.argv[1:]):
        m = YOLO(model)
        for p in sorted(Path("night_v1/images/val").glob("*.jpg")):
            label = (Path("night_v1/labels/val") / (p.stem + ".txt")).read_text()
            boxes = m.predict(
                str(p), imgsz=640, conf=0.25, iou=0.5, verbose=False, device="cpu"
            )[0].boxes.data.tolist()
            score = 0
            if label:
                _, x, y, b, h = map(float, label.split())
                ref = [
                    1600 * (x - b / 2),
                    900 * (y - h / 2),
                    1600 * (x + b / 2),
                    900 * (y + h / 2),
                ]
                score = max([iou(bb, ref) for bb in boxes], default=0)
            w.writerow(
                [
                    tag,
                    p.stem,
                    int(bool(label)),
                    len(boxes),
                    score,
                    max([bb[4] for bb in boxes], default=0),
                ]
            )
