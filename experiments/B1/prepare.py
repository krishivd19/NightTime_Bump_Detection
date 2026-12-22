"""Rebuild the night dataset from local nuScenes sample + sweep images."""

import csv
import hashlib
import shutil
import sys
from pathlib import Path

source = Path(sys.argv[1])
root = Path("night_v1")
paths = {
    p.stem.split("__")[-1]: p
    for sub in ("samples", "sweeps")
    for p in (source / sub / "CAM_FRONT").glob("*.jpg")
}
with open("labels.csv") as f:
    for row in csv.DictReader(f):
        src = paths[row["timestamp_us"]]
        if hashlib.sha256(src.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected source bytes in {src}")
        for name in ["images", "labels"]:
            (root / name / row["split"]).mkdir(exist_ok=True, parents=True)
        shutil.copyfile(
            src, root / "images" / row["split"] / (row["image_id"] + ".jpg")
        )
        (root / "labels" / row["split"] / (row["image_id"] + ".txt")).write_text(
            row["yolo"]
        )
(root / "data.yaml").write_text("train: images/train\nval: images/val\nnames: [bump]\n")
