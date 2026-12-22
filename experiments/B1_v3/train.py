"""Run from the directory containing v3. Pass a trusted B1 checkpoint."""

import sys
from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(sys.argv[1])
    model.train(
        data=str(Path("v3/data.yaml").resolve()),
        epochs=3,
        imgsz=640,
        batch=8,
        freeze=16,
        optimizer="AdamW",
        lr0=0.00024,
        warmup_epochs=1,
        patience=0,
        seed=42,
        mosaic=0,
        mixup=0,
        scale=0.08,
        translate=0.04,
        hsv_v=0.15,
        workers=0,
        device="cpu",
        project=str(Path("runs").resolve()),
        name="B1_v3",
        plots=False,
        save_period=1,
    )
