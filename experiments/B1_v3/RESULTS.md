# B1 v3 results

Fixed 0.25 confidence, 0.50 NMS IoU and 0.50 box matching IoU. The three-epoch run continued from B1 v2. No inference filters added.

| Frame-level measure | v2 | v3 |
|---|---:|---:|
| Existing apparent unmarked matches | 13/30 | 14/30 |
| Existing striped matches | 22/28 | 22/28 |
| Reviewed backgrounds with predictions | 4/15 | 4/15 |
| IDD-AW 106 alert frames | 1/25 | 1/25 |
| IDD-AW 131 alert frames | 1/30 | 1/30 |
| IDD-AW 149 alert frames | 2/16 | 1/16 |
| IDD-AW 80 alert frames | 4/35 | 3/35 |

All six v3 alert frames were also flagged by v2. The two removed alerts were above the roadway in 149 sample 0 and 80 sample 8. Both models still flagged sky or wires in 131 sample 22 and 80 sample 9. Review of the remaining boxes includes glare and transverse stripes. These sequences lack verified crossing labels. Do not interpret alert counts as false-positive rates or estimate Indian crossing recall. The one-frame gain on earlier data could reflect sampling variability. Retain v2 as the reference until new routes with verified positives are available.
