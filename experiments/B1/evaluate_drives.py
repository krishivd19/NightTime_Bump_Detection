"""Run B1 on the same three CAM_FRONT sequences as B0. Supply checkpoint and directory containing n1022, n1052, n1086."""

import csv
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from review import events, overlap, roi

torch.set_num_threads(4)
cv2.setNumThreads(1)
m = YOLO(sys.argv[1])
with open("drive_predictions.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["scene", "frame", "time_s", "approach", "boxes", "iou", "xyxy_score"])
    for id in events:
        paths = sorted((Path(sys.argv[2]) / ("n" + id)).glob("*.jpg"))
        assert len(paths) == {"1022": 233, "1052": 234, "1086": 232}[id]
        for i, p in enumerate(paths):
            preds = m.predict(
                str(p), imgsz=640, conf=0.01, iou=0.5, device="cpu", verbose=False
            )[0].boxes.data.tolist()
            bs = [b[:5] for b in preds if b[4] >= 0.25]
            k, ref = roi(id, i)
            w.writerow(
                [
                    id,
                    i,
                    (int(p.stem) - int(paths[0].stem)) / 1e6,
                    k,
                    len(bs),
                    max([overlap(b, ref) for b in bs], default=0),
                    bs,
                ]
            )
        f.flush()
        print(id, flush=True)
