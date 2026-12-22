"""Extract a reviewed crossing window without assigning automatic labels."""

import argparse, csv, hashlib
from pathlib import Path
import cv2

p = argparse.ArgumentParser()
p.add_argument("video", type=Path)
p.add_argument("--start", type=float, required=True)
p.add_argument("--end", type=float, required=True)
p.add_argument("--route", required=True)
p.add_argument("--split", choices=["train", "test"], required=True)
p.add_argument("--location-evidence", required=True)
p.add_argument("--crossing-evidence", required=True)
a = p.parse_args()
cap = cv2.VideoCapture(str(a.video))
fps = cap.get(cv2.CAP_PROP_FPS)
if not cap.isOpened() or not fps > 0 or not 0 <= a.start < a.end:
    raise ValueError("Check video and time window")
with a.video.open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
d = Path("crossings")
d.mkdir(exist_ok=True)
manifest = d / "manifest.csv"
if manifest.exists():
    for row in csv.DictReader(manifest.open()):
        if row["split"] != a.split and (
            row["route"] == a.route or row["video_sha256"] == sha
        ):
            raise ValueError("Route or recording already in the other split")
with manifest.open("a") as f:
    w = csv.writer(f)
    if f.tell() == 0:
        w.writerow(
            [
                "file",
                "video_sha256",
                "route",
                "split",
                "frame",
                "seconds",
                "location_evidence",
                "crossing_evidence",
                "status",
            ]
        )
    start = round(a.start * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(start, round(a.end * fps)):
        ok, im = cap.read()
        if not ok:
            break
        if (i - start) % max(1, round(fps / 4)):
            continue
        path = d / f"{sha[:16]}_{i:08d}.jpg"
        if path.exists():
            continue
        if not cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise IOError(path)
        w.writerow(
            [
                path.name,
                sha,
                a.route,
                a.split,
                i,
                round(i / fps, 3),
                a.location_evidence,
                a.crossing_evidence,
                "needs_box_review",
            ]
        )
cap.release()
