# B1 v4 • road and time filters for B1 v3

No retraining. Use a trusted B1 v3 checkpoint with Ultralytics 8.4.250, OpenCV and NumPy.

```bash
python filter_b1.py best.pt drive.mp4 annotated.mp4 --horizon 0.53
python test_filter.py
```

Use one continuous fixed-camera clip per invocation, constant frame rate of at least 5 fps. Output is silent. Never reuse the same RoadFilter across cuts or cameras. In a stream call step with monotonic capture timestamps in seconds. Supply current boxes as pixel xyxy coordinates followed by confidence. Inspect the cyan polygon and adjust horizon for camera mounting, inclines and curves. A center outside the trapezoid is suppressed. The trapezoid approximates the road and cannot follow bends or estimate drivable area.

A current road detection must match a previous road box 55–240 ms earlier. Require horizontal overlap of at least 55% of the narrower width, a width ratio within a factor of two and normalized vertical displacement between −0.028 and +0.12. No stale boxes are emitted. These initial settings allow a missed frame at 12 fps. Persistent markings and glare can pass. Early or fast crossings can be missed. Research prototype only.

## Measured at confidence 0.25 and match IoU 0.50

| Frame measure | Raw | Road | Road + time |
|---|---:|---:|---:|
| Validation backgrounds flagged | 4/10 | 4/10 | 2/10 |
| Validation striped matches | 22/28 | 22/28 | 21/28 |
| Three reserved drives, stripe matches | 62/99 | 62/99 | 59/99 |
| Reserved frames outside reference windows flagged | 17/600 | 17/600 | 6/600 |
| IDD-AW samples flagged | 6/106 | 4/106 | unavailable |

Frame 0 in scene 1002 accounts for one suppressed validation alarm because no history exists. The other is frame 112. False alarms remain at 1002 frame 4 and 1017 frame 5. Out-of-window frames include visible stripes beyond the approximate reference windows. Their counts cannot be equated to false positives. Four of four marked approaches retained a match. First matched frame in 1052 shifted from 3.75 to 4.25 seconds. No shift in the other three. This does not measure distance or time to impact.

Indian samples are discontinuous. Only the road filter was evaluated. It suppressed sky boxes in 131 sample 22 and 80 sample 9. No verified Indian residential unmarked crossing video was obtained. Generalization to unpainted humps is unknown.

## Reproduce

Run from this folder. score.py uses the saved B1 v3 predictions and the repository's Indian sample results. To regenerate drive predictions, use ../B1/evaluate_drives.py with the B1 v3 weights and root containing n1022, n1052 and n1086. For validation include n1002 and n1017 and supply the original B1 labels. Frames must be ordered by nuScenes timestamps. show.py requires FFmpeg.

```bash
python score.py ../B1_v3/indian.csv
python check_val.py best.pt /path/to/scene_root /path/to/night_v1
python show.py /path/to/scene_root
```

Source data and derived annotations from nuScenes by nuTonomy, Caesar et al., CC BY-NC-SA 4.0. See ../B1 and ../B1_v3 for IDD-AW terms, data sources and split details.
