import csv, cv2, torch, subprocess, json
from pathlib import Path
import numpy as np
from ultralytics import YOLO

torch.set_num_threads(4)
cv2.setNumThreads(1)
models = [YOLO(p) for p in ["pilot_v2.pt", "runs/B1_v3/weights/best.pt"]]
proc = subprocess.Popen(
    "ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1280x466 -r 4 -i - -c:v libx264 -threads 2 -crf 20 -pix_fmt yuv420p -movflags +faststart India-review.mp4".split(),
    stdin=subprocess.PIPE,
)


def txt(x, y, t, color=(239, 240, 236), size=0.56):
    cv2.putText(panel, t, (x, y), 0, size, color, 1, cv2.LINE_AA)


with open("indian.csv", "w") as out:
    w = csv.writer(out)
    w.writerow(["image", "model", "boxes", "xyxy_conf"])
    for r in csv.DictReader(open("frames.csv")):
        if r["group"] != "review":
            continue
        name = r["filename"]
        s, i, _ = name.split("_")
        image = cv2.imread("india/" + name)
        h, b = image.shape[:2]
        panel = np.full((466, 1280, 3), (33, 23, 16), np.uint8)
        for j, model in enumerate(models):
            preds = model.predict(
                image, conf=0.25, iou=0.5, imgsz=640, device="cpu", verbose=False
            )[0].boxes.data.tolist()
            w.writerow([name, j + 2, len(preds), json.dumps([a[:5] for a in preds])])
            tile = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
            for x, y, u, v, score, c in preds:
                l, t = int(x * 640 / b), int(y * 360 / h)
                cv2.rectangle(
                    tile,
                    (l, t),
                    (int(u * 640 / b), int(v * 360 / h)),
                    (25, 198, 255),
                    2,
                )
                cv2.putText(
                    tile,
                    "%.2f" % score,
                    (l, max(t - 3, 15)),
                    0,
                    0.55,
                    (25, 198, 255),
                    2,
                )
            panel[45:405, 640 * j : 640 * (j + 1)] = tile
            txt(
                15 + j * 640,
                29,
                ["B1 v2    /    Reference", "B1 v3    /    Candidate"][j],
            )
            txt(476 + j * 640, 29, "Predictions   " + str(len(preds)), (118, 225, 192))
        txt(
            15,
            430,
            "IDD-AW   /   India     |     Sequence "
            + s
            + "     |     Sample "
            + str(int(i))
            + "     |     Confidence 0.25     |     No confirmed bump labels",
        )
        txt(
            15,
            454,
            "Research review   /   Sampled stills at 4 fps, not real-time footage. Yellow boxes show model predictions.",
            (195, 186, 174),
            0.5,
        )
        proc.stdin.write(panel.tobytes())
proc.stdin.close()
assert proc.wait() == 0
