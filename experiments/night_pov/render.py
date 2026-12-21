import subprocess

import cv2

from review import json, methods, np, roi, sys, time

cv2.setNumThreads(1)
lut = np.rint((np.arange(256) / 255) ** 0.7 * 255).astype("uint8")
cl = cv2.createCLAHE(2.0, (8, 8))


def enhance(f):
    l = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
    l[:, :, 0] = cl.apply(l[:, :, 0])
    return cv2.cvtColor(l, cv2.COLOR_LAB2BGR)


white = (250, 249, 245)
yellow = (50, 210, 255)
mint = (195, 240, 85)
muted = (190, 170, 143)


def label(f, s, x, y, size=0.52, color=white, b=1):
    cv2.putText(f, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, b, cv2.LINE_AA)


def render(id):
    a = json.load(open(id + ".json"))
    title = {
        "1022": "Dark junction",
        "1052": "Oncoming headlights",
        "1086": "Two residential humps",
    }[id]
    proc = subprocess.Popen(
        f"ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 1280x880 -r 24 -i - -c:v libx264 -threads 2 -preset veryfast -crf 19 -pix_fmt yuv420p -movflags +faststart {id}.mp4".split(),
        stdin=subprocess.PIPE,
    )
    for i, row in enumerate(a):
        f = cv2.imread("n" + id + "/" + row[0])
        g = cv2.LUT(f, lut)
        t = time(row) - time(a[0])
        k, ref = roi(id, i)
        canvas = np.full((880, 1280, 3), (37, 26, 15), np.uint8)
        label(canvas, "B0    /    " + id + "     " + title, 18, 32, 0.75, white, 2)
        label(canvas, "nuScenes    CAM_FRONT", 705, 31, 0.57, mint)
        label(canvas, f"{t:05.2f} s     #{i:03}", 1080, 32, 0.62, white)
        for j, (v, bs) in enumerate(zip([f, enhance(f), g, enhance(g)], row[1])):
            x = j % 2 * 640
            y = 48 + j // 2 * 396
            label(canvas, methods[j], x + 16, y + 24, 0.59, white, 1)
            peak = max([b[4] for b in bs], default=0)
            label(
                canvas,
                ("Top score   %.3f" % peak if peak else "Top score   <0.01"),
                x + 416,
                y + 24,
                0.51,
                yellow if peak >= 0.25 else muted,
            )
            fr = cv2.resize(v, (640, 360), interpolation=cv2.INTER_AREA)
            if k:
                l, u, r, d = np.rint(ref * 0.4).astype(int)
                cv2.rectangle(fr, (l, u), (min(r, 638), min(d, 358)), mint, 2)
            for b in bs:
                if b[4] < 0.25:
                    continue
                l, u, r, d = np.rint(np.array(b[:4]) * 0.4).astype(int)
                cv2.rectangle(fr, (l, u), (min(638, r), min(358, d)), yellow, 2)
                l = min(l, 500)
                u = u - 24 if u >= 24 else u + 3
                cv2.rectangle(fr, (l, u), (l + 123, u + 21), yellow, -1)
                label(fr, "bump %.3f" % b[4], l + 3, u + 16, 0.46, (0, 0, 0))
            canvas[y + 36 : y + 396, x : x + 640] = fr
        label(canvas, "GREEN   Manual stripe area (approx.)", 18, 866, 0.55, mint)
        label(canvas, "YELLOW   YOLOv8n box at 0.25 or higher", 438, 866, 0.55, yellow)
        label(canvas, "Epoch 10    /    640 px", 1045, 866, 0.55, white)
        end = time(a[i + 1]) - time(a[0]) if i + 1 < len(a) else t + 1 / 12
        proc.stdin.write(canvas.tobytes() * (round(end * 24) - round(t * 24)))
    proc.stdin.close()
    assert proc.wait() == 0


for id in sys.argv[1:]:
    render(id)
