# B1 night pilot

Eight epochs starting from B0. At confidence 0.25, a match requires a predicted box covering the annotated region with IoU ≥ 0.50.

| Queenstown validation | B0 | B1 |
|---|---:|---:|
| Positive frames matched | 8/28 | 26/28 |
| Background frames triggering alerts | 3/10 | 5/10 |

See comparison.csv for paired predictions and results.csv for training metrics. The validation positives span only two approaches. Adjacent images are correlated.

## Reserved night drives

Across 699 distinct front-camera frames, B1 matched 73/99 approximate stripe boxes at IoU ≥ 0.30 and 66/99 at IoU ≥ 0.50. At the stricter cutoff, matches were 21/29 in scene 1022, 11/21 in 1052 and 17/25 plus 17/24 in 1086. Another 50 frames triggered outside these four marked windows and need review before assigning false positives.

Collect more independent routes with unmarked bumps, worn paint and weaker lighting. Include flat transverse lines, road lettering and glare as hard negatives after verifying the road surface. Keep these validation and test routes reserved. Measure time to first reliable detection and false alerts per minute before considering driver warnings.
