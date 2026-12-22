# B1 v2 • nighttime bump detection

This experiment continues the B1 pilot using front-facing RGB only. It adds 101 training frames, keeping all 38 original validation images and all three full evaluation drives separate. The resulting 197 training images comprise 134 positives and 63 background images. The additional challenge split has 30 positives and five background images. It is excluded from training and checkpoint selection.

## Provenance and limits

* **a** — 64 training frames from 18 recordings and 30 challenge frames from eight other recordings. [Shenoy et al., Speed Breaker and Rumbler Detection Dataset](https://huggingface.co/datasets/Aditya2302/speed-breaker-rumbler-dataset), [paper](https://ieeexplore.ieee.org/document/11517886), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retained their YOLO boxes on manually screened nighttime views of apparent unpainted humps. The source combines rumblers and bumps under one label. Some may be road seams or worn markings. Camera vehicle, exact geography, physical height and route independence are unverified. Frames from the same recording are correlated.
* **mine** — 20 new nuScenes front camera views sampled only on existing training routes. B1 proposed boxes at confidence ≥0.12. Road crops reviewed for glare, lettering, lines and shadows with no clear bump. Training only. [nuScenes](https://www.nuscenes.org/nuscenes) by nuTonomy, Caesar et al., [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
* **low** — 17 low-light backgrounds and five challenge backgrounds from a separate Indian driving sequence. [IDD-AW](https://iddaw.github.io/) via [HF mirror](https://huggingface.co/datasets/Furqan7007/IDDAW_OFFICIAL), subject to IDD-AW research terms. Includes twilight. No IDD pixels are redistributed. All background labels mean no visible bump in the reviewed frame.
* All new frames resized to width 1280. Original image SHA256 values in additions.csv. No exact JPEG matches against local B0 images, B1 or the reserved drives. Near duplicates and recurring locations remain possible. Research use only.

## Reproduce

With Python 3.12 and ultralytics 8.4.250 on CPU, unpack dataset1.zip in this directory and obtain IDD-AW and nuScenes under their respective terms. Start in a fresh directory with these scripts and additions.csv. NU_ROOT should contain samples and sweeps under CAM_FRONT or nNNNN timestamp folders. Use a trusted B1 pilot checkpoint.

```bash
python prepare.py /path/to/night_v1 /path/to/NU_ROOT /path/to/IDD_ROOT
OMP_NUM_THREADS=4 python train.py /path/to/pilot/best.pt
python evaluate.py pilot /path/to/pilot/best.pt
python evaluate.py updated runs/B1_v2/weights/best.pt
python ../B1/evaluate_drives.py runs/B1_v2/weights/best.pt /path/to/scene_folders
```

Evaluation uses confidence 0.25, NMS IoU 0.5, and counts positive frames with at least one box matching at IoU 0.5. A background alarm is any box on a reviewed negative frame. No postprocessing or threshold tuning. Distinct alert events and advance warning time require separate measurement.
