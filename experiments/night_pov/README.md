# Front camera night test

Source: nuScenes by nuTonomy (Motional), CC BY-NC-SA 4.0, for noncommercial research. Credit: Caesar et al., “nuScenes: A multimodal dataset for autonomous driving”, CVPR 2020. Derived comparison videos and frame annotations shared under https://creativecommons.org/licenses/by-nc-sa/4.0/ . Source and terms: https://www.nuscenes.org/nuscenes
Frame mirrors: https://huggingface.co/datasets/Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT and https://huggingface.co/datasets/Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT_Sweeps

The three scenes use the Singapore recording vehicle’s forward-facing CAM_FRONT only. No ground-truth sensor data, localization, map, speed or other camera feeds enter the detector. The videos combine time-ordered keyframes and intermediate camera images. The display holds frames to approximate the original timestamps at 24 fps. All counts use unique source frames, not the repeated frames. No audio.

## Reproduce
Use Python with PyTorch, Ultralytics 8.4.250, NumPy and OpenCV, plus ffmpeg for the videos. Use your own copy of the nuScenes trainval images. For each scene put all CAM_FRONT images from samples and sweeps within the inclusive microsecond bounds below into a folder named n followed by the scene number. Rename images to TIMESTAMP.jpg without changing pixel values. Put the folders next to these scripts. Use the trained epoch-10 B0 checkpoint (SHA256 9fa3fce68eda3b5d52678b85afbafaa82e1e12ea544647805601b76174f204db).

| Scene | First timestamp | Last timestamp |
| --- | --- | --- |
| 1022 | 1542194160112460 | 1542194179662460 |
| 1052 | 1542798931612460 | 1542798951112460 |
| 1086 | 1542800568012460 | 1542800587512487 |

Run from the scripts directory:
```sh
for id in 1022 1052 1086; do python compare.py best.pt n$id $id.json; done
python review.py 1022 1052 1086
python render.py 1022 1052 1086
python crop.py best.pt
python summary.py
```

## Evaluation
Each original image is 1600 by 900. We compare unmodified BGR, CLAHE on LAB lightness with limit 2 and 8 by 8 grid, gamma 0.7 applied to each channel, then gamma followed by CLAHE. Separately, the crop uses x 320:1280 and y 450:900 on the original image and restores boxes to full coordinates. All methods use the same model at 640, NMS IoU 0.50. We retain scores down to 0.01 for diagnosis and display boxes from 0.25. A score below 0.01 is logged as 0 when absent.

Green rectangles indicate hand-estimated visible stripe areas. We interpolated between manually inspected frames in four clear-view windows (zero-based inclusive frames 24–52, 36–56, 12–36 and 195–218). A match requires a predicted box with confidence at least 0.25 and IoU at least 0.30 with this approximate rectangle. Other detections may be outside reviewed windows. A positive frame just has a prediction. It is not necessarily correct. Full-height artifacts are boxes covering over 90% of the image height. This is a small diagnostic test, not formal ground truth, a distance measurement or a crossing time study.
