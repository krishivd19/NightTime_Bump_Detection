# B1 pilot • front-camera night images

Source: nuScenes by nuTonomy (Motional), Caesar et al., CVPR 2020, https://www.nuscenes.org/nuscenes . Noncommercial research data and derived annotations under CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/ . Camera frames are unmodified JPEGs from the trainval CAM_FRONT sample and sweep archives mirrored at https://huggingface.co/datasets/Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT and https://huggingface.co/datasets/Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT_Sweeps .

## Selection
Screened 22 scene descriptions containing night and bump. Excluded B0 scenes 1022, 1052 and 1086, nearby routes and ambiguous approaches. Used sampled ego trajectory metadata only to audit location separation within each map. Closest observed separation from a reserved scene was approximately 316 m. The detector receives images only. Source image IDs and SHA256 hashes are in manifest.csv. Frame indices start at zero in the sorted combined samples and sweeps from the first to last front camera keyframe inclusive.

Training: Holland Village scenes 1054, 1055, 1056, 1057 and 1063. Seven approaches and 26 background images.
Validation: Queenstown scenes 1002 and 1017. Two approaches and ten background images. These validation routes approach each other, so even two distinct approaches may show the same physical hump. Frames are correlated.

## Labels
One class, 0 bump. Boxes enclose the visible extent of striped speed humps including the portion across the adjacent lane when apparent. Manually selected key rectangles on a 320 by 180 review grid were interpolated between anchors. The road crops were visually reviewed. Boxes are approximate, especially under glare. Empty files denote reviewed background including road text, lane lines, vehicles and glare. These labels do not establish physical height or crossing time. No confirmed unmarked bump positives are included.

Run train_b1.py with the epoch 10 B0 checkpoint from the directory containing night_v1. The pilot adapts to night images only. Preserve B0 separately. Assess both on held-out drives before deployment.

## Reproduce
Use Python 3.12 with PyTorch CPU, Ultralytics 8.4.250, NumPy and OpenCV. The checkpoint used to initialize the pilot has SHA256 9fa3fce68eda3b5d52678b85afbafaa82e1e12ea544647805601b76174f204db. Only annotations and source metadata are committed. From this folder run

```bash
python prepare.py /path/to/nuscenes
python train_b1.py /path/to/B0/best.pt
python eval_b1.py /path/to/B0/best.pt runs/B1_pilot/weights/best.pt
python evaluate_drives.py runs/B1_pilot/weights/best.pt /path/to/scene_folders
```

The source root must contain the original samples/CAM_FRONT and sweeps/CAM_FRONT subdirectories. Prepare the three reserved scene folders as documented in ../night_pov/README.md. The validation comparison uses one reference per positive image and confidence 0.25. Drive comparison uses manual stripe envelopes from the earlier B0 study. Do not interpret these as official nuScenes detection annotations.
