import json
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from review import events

torch.set_num_threads(2)
cv2.setNumThreads(1)
model = YOLO(sys.argv[1])
for id in events:
    rows = []
    for path in sorted(Path("n" + id).glob("*.jpg")):
        im = cv2.imread(str(path))[450:900, 320:1280].copy()
        p = model.predict(
            im, imgsz=640, conf=0.01, iou=0.5, device="cpu", verbose=False
        )[0]
        bs = p.boxes.data.numpy().copy()
        bs[:, :4] += [320, 450, 320, 450]
        rows.append(bs.tolist())
    json.dump(rows, open(id + "crop.json", "w"))
    print(id, len(rows), sum(bool(r and r[0][4] >= 0.25) for r in rows), flush=True)
