"""Train the B0 detector from an extracted QU Bumps v2 YOLOv8 export."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import tempfile
import numpy as np
import torch
import yaml
from ultralytics import YOLO


def convert(line):
    label, *coords = line.split()
    if int(label) not in keep:
        return None
    a = np.array(coords, dtype=float)
    if len(a) == 4:
        x, y, w, h = a
        lo, hi = [x - w / 2, y - h / 2], [x + w / 2, y + h / 2]
    else:
        assert len(a) >= 6 and len(a) % 2 == 0
        pts = a.reshape(-1, 2)
        lo, hi = pts.min(0), pts.max(0)
    assert min(lo) >= -0.01 and max(hi) <= 1.01
    lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
    assert np.all(hi > lo)
    return "0 " + " ".join(map(str, np.r_[(lo + hi) / 2, hi - lo]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        YOLO(str(args.resume)).train(resume=True, device=args.device)
        raise SystemExit
    src = args.source.resolve()
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=True)

    names = yaml.safe_load((src / "data.yaml").read_text())["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    keep = {
        int(i)
        for i, n in names.items()
        if re.sub("[^a-z]", "", n.lower()) in {"speedbump", "unmarkedbump"}
    }
    print(names, "Bump IDs", keep)
    assert len(keep) == 2, "Check class spelling in data.yaml"
    data = Path(tempfile.mkdtemp(dir=work))
    cfg = {"path": str(data), "names": ["bump"]}
    split_stats = {}
    seen, positives = set(), []
    for split, folder in [("train", "train"), ("val", "valid"), ("test", "test")]:
        base = src / folder
        if split == "val" and not base.exists():
            base = src / "val"
        if split == "test" and not (base / "images").exists():
            continue
        out = data / split
        for sub in ["images", "labels"]:
            (out / sub).mkdir(parents=True)
        total = count = 0
        for im in sorted((base / "images").iterdir()):
            if im.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            digest = hashlib.sha256(im.read_bytes()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            txt = base / "labels" / (im.stem + ".txt")
            assert txt.exists(), f"Review missing annotation {txt}"
            boxes = [convert(s) for s in txt.read_text().splitlines() if s.strip()]
            boxes = [b for b in boxes if b]
            (out / "labels" / txt.name).write_text("\n".join(boxes))
            shutil.copyfile(im, out / "images" / im.name)
            total += 1
            count += len(boxes)
            if split == "train" and boxes:
                positives.append((im, boxes))
        print(split, total, "images", count, "boxes")
        split_stats[split] = {"images": total, "boxes": count}
        assert count > 0
        cfg[split] = split + "/images"
    config = data / "bumps.yaml"
    config.write_text(yaml.safe_dump(cfg))
    model = YOLO(args.weights)

    def save_run_metadata(trainer):
        import ultralytics

        metadata = dict(
            dataset="qu-j2rlc/bumps-woskd/2",
            splits=split_stats,
            classes=names,
            merged_ids=sorted(keep),
            torch=str(torch.__version__),
            ultralytics=ultralytics.__version__,
            device=str(trainer.device),
        )
        (Path(trainer.save_dir) / "baseline.json").write_text(
            json.dumps(metadata, indent=2)
        )

    model.add_callback("on_train_start", save_run_metadata)
    model.train(
        data=str(config),
        epochs=args.epochs,
        imgsz=640,
        batch=8,
        patience=20,
        seed=42,
        device=args.device,
        workers=2,
        plots=True,
        project=str(work),
        name="B0",
    )
