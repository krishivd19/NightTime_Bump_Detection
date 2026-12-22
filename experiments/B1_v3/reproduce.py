"""Stage only the exact reviewed IDD-AW images from a local research copy."""

from pathlib import Path
import csv, hashlib, shutil, sys

base = Path(sys.argv[1])
dest = Path("india")
dest.mkdir()
seen = set()
for r in csv.DictReader(open("frames.csv")):
    group, frame = r["filename"].split("_", 1)
    split = "val" if r["group"] == "review" else "train"
    p = base / split / "rgb" / group / frame
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != r["sha256"] or digest in seen:
        raise ValueError(str(p))
    seen.add(digest)
    shutil.copy(p, dest / r["filename"])
