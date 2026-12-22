from pathlib import Path
import cv2, torch, csv, sys
from ultralytics import YOLO

torch.set_num_threads(4)


def overlap(a, b):
    x, y, u, v = a[:4]
    l, t, r, d = b
    z = max(0, min(u, r) - max(x, l)) * max(0, min(v, d) - max(y, t))
    return z / ((u - x) * (v - y) + (r - l) * (d - t) - z)


def run(tag, weights):
    model = YOLO(weights)
    with open(tag + ".csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "file", "positive", "boxes", "best_iou", "score"])
        for split in ["val", "challenge"]:
            counts = [0] * 6
            for path in sorted(Path("v2/images", split).glob("*.jpg")):
                label = Path("v2/labels", split, path.stem + ".txt").read_text().strip()
                im = cv2.imread(str(path))
                h, w = im.shape[:2]
                boxes = model.predict(
                    im, imgsz=640, conf=0.25, iou=0.5, device="cpu", verbose=False
                )[0].boxes.data.tolist()
                best = 0
                if label:
                    _, x, y, b, d = map(float, label.split())
                    ref = [
                        (x - b / 2) * w,
                        (y - d / 2) * h,
                        (x + b / 2) * w,
                        (y + d / 2) * h,
                    ]
                    best = max([overlap(a, ref) for a in boxes], default=0)
                writer.writerow(
                    [
                        split,
                        path.stem,
                        int(bool(label)),
                        len(boxes),
                        best,
                        max([a[4] for a in boxes], default=0),
                    ]
                )
                counts = [
                    a + b
                    for a, b in zip(
                        counts,
                        [
                            bool(label),
                            best >= 0.3,
                            best >= 0.5,
                            not label,
                            not label and bool(boxes),
                            len(boxes) if not label else 0,
                        ],
                    )
                ]
            print(tag, split, counts, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
