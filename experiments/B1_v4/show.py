import sys
from filter_b1 import RoadFilter
import cv2, csv, json, numpy as np, subprocess
from review import roi
from pathlib import Path

cv2.setNumThreads(1)
p = subprocess.Popen(
    "ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 1280x480 -r 24 -i - -c:v libx264 -threads 3 -b:v 3600k -preset veryfast -pix_fmt yuv420p -movflags +faststart B1-filtered.mp4".split(),
    stdin=subprocess.PIPE,
)
rows = list(csv.DictReader(open("filtered.csv")))


def text(x, y, s, col=(248, 245, 236), z=0.57):
    cv2.putText(canvas, s, (x, y), 0, z, col, 1, cv2.LINE_AA)


for scene in ["1022", "1052", "1086"]:
    a = sorted((Path(sys.argv[1]) / ("n" + scene)).glob("*.jpg"))
    old = [
        r for r in csv.DictReader(open("drive_predictions.csv")) if r["scene"] == scene
    ]
    d = [r for r in rows if r["scene"] == scene]
    assert len(d) == len(a)
    for i, r in enumerate(d):
        k, ref = roi(scene, i)
        canvas = np.full((480, 1280, 3), (38, 27, 16), np.uint8)
        img = cv2.resize(
            cv2.imread(str(a[i])), (640, 360), interpolation=cv2.INTER_AREA
        )
        t = float(r["time_s"])
        text(18, 29, "B1 v3    /    Raw")
        text(659, 29, "B1 v3    /    Road + time")
        text(983, 29, f"nuScenes  {scene}    {t:05.2f} s")
        for x, bs in [
            (0, json.loads(old[i]["xyxy_score"])),
            (640, json.loads(r["xyxy_score"])),
        ]:
            view = img.copy()
            if x:
                cv2.polylines(
                    view, [RoadFilter().polygon(640, 360)], True, (218, 180, 30), 1
                )
            if k:
                l, u, v, b = np.rint(ref * 0.4).astype(int)
                cv2.rectangle(
                    view, (l, u), (min(v, 638), min(b, 358)), (170, 255, 61), 2
                )
            for box in bs:
                if box[4] < 0.25:
                    continue
                l, u, v, b = np.rint(np.array(box[:4]) * 0.4).astype(int)
                cv2.rectangle(
                    view, (l, u), (min(v, 638), min(b, 358)), (10, 194, 250), 2
                )
                xx = min(l, 520)
                yy = max(u - 23, 0)
                cv2.rectangle(view, (xx, yy), (xx + 110, yy + 21), (10, 194, 250), -1)
                cv2.putText(
                    view,
                    "bump %.2f" % box[4],
                    (xx + 4, yy + 16),
                    0,
                    0.47,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
            canvas[45:405, x : x + 640] = view
        text(18, 436, "GREEN    Approximate reviewed stripe area", (170, 255, 61))
        text(658, 436, "YELLOW    Model prediction at 0.25 or higher", (10, 194, 250))
        text(
            18,
            464,
            "nuScenes by nuTonomy     /     CAM_FRONT     /     CC BY-NC-SA 4.0     /     Cyan guide shows road region",
            (198, 180, 159),
            0.48,
        )
        end = float(d[i + 1]["time_s"]) if i + 1 < len(d) else t + 1 / 12
        p.stdin.write(canvas.tobytes() * (round(end * 24) - round(t * 24)))
p.stdin.close()
assert p.wait() == 0
