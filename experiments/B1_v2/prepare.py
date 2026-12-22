"""Rebuild from local copies of the source data and the B1 pilot."""

import csv, hashlib, shutil, sys
from pathlib import Path
import cv2

baseline, nu, idd = map(Path, sys.argv[1:4])
out = Path("v2")
timestamp = {
    p.stem.split("__")[-1]: p
    for p in nu.rglob("*.jpg")
    if "CAM_FRONT" in str(p) or p.parent.name.startswith("n10")
}
for kind in ["images", "labels"]:
    for split in ["train", "val"]:
        shutil.copytree(baseline / kind / split, out / kind / split)
    (out / kind / "challenge").mkdir()
shutil.copy(baseline / "data.yaml", out)
for row in csv.DictReader(open("additions.csv")):
    p = Path(row["source"])
    if row["id"].startswith("mine"):
        p = timestamp[p.stem]
    if row["id"].startswith("low"):
        group, file = p.name.split("_", 1)
        p = idd / "train" / "rgb" / group / file
    if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(p)
    im = cv2.imread(str(p))
    h, b = im.shape[:2]
    im = cv2.resize(im, (1280, round(1280 * h / b)), interpolation=cv2.INTER_AREA)
    assert cv2.imwrite(str(out / "images" / row["split"] / (row["id"] + ".jpg")), im)
    (out / "labels" / row["split"] / (row["id"] + ".txt")).write_text(row["label"])
