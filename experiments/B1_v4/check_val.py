import csv, torch, json, sys
from pathlib import Path
from ultralytics import YOLO
from filter_b1 import RoadFilter
from review import overlap

torch.set_num_threads(4)
m = YOLO(sys.argv[1])
with open("validation.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["image", "positive", "raw", "road", "confirmed"])
    for s in ["1002", "1017"]:
        paths = sorted((Path(sys.argv[2]) / ("n" + s)).glob("*.jpg"))
        labels = {
            int(p.stem.split("_")[-1]): p
            for p in (Path(sys.argv[3]) / "labels/val").glob(s + "*.txt")
        }
        gate = RoadFilter()
        for i in sorted({j for k in labels for j in range(max(0, k - 3), k + 1)}):
            raw = m.predict(
                str(paths[i]),
                imgsz=640,
                conf=0.25,
                iou=0.5,
                device="cpu",
                verbose=False,
            )[0].boxes.data.tolist()
            road, kept = gate.step(raw, 1600, 900, int(paths[i].stem) / 1e6)
            if i not in labels:
                continue
            lab = labels[i].read_text().strip()
            if lab:
                _, x, y, b, h = map(float, lab.split())
                ref = [
                    1600 * (x - b / 2),
                    900 * (y - h / 2),
                    1600 * (x + b / 2),
                    900 * (y + h / 2),
                ]
            w.writerow(
                [
                    labels[i].stem,
                    int(bool(lab)),
                    *[
                        int(
                            any(overlap(box, ref) >= 0.5 for box in boxes)
                            if lab
                            else bool(boxes)
                        )
                        for boxes in [raw, road, kept]
                    ],
                ]
            )
