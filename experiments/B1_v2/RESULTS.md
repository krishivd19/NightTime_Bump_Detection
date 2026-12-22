# Six-epoch retraining results

Confidence 0.25 and match IoU 0.50. Values count frames. See pilot.csv and updated.csv for the paired review and results.csv for training.

| Measure | B1 | B1 v2 |
|---|---:|---:|
| Validation positives matched | 26/28 | 22/28 |
| Validation backgrounds triggering | 5/10 | 4/10 |
| Apparent unmarked positives matched | 10/30 | 13/30 |
| Indian low-light backgrounds triggering | 3/5 | 0/5 |
| Reserved 1022 matches | 21/29 | 26/29 |
| Reserved 1052 matches | 11/21 | 8/21 |
| Reserved 1086 matches | 34/49 | 31/49 |
| Predictions outside reviewed windows, frames | 50/600 | 17/600 |

The three drives have approximate stripe boxes. Out-of-window detections require review before classification. At looser 0.30 IoU the unpainted challenge moves from 18 to 17 matches, so the gain at 0.50 may reflect localization. The five Indian negatives come from one sequence. The new model still triggers on transverse white lines. Keep both versions for research and collect verified Indian dashcam crossings of unpainted humps before drawing safety conclusions.
