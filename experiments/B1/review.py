import csv
import json
import sys

import numpy as np

# Approximate visible stripe envelopes on a 480x270 reference grid
events = {
    "1022": [
        [
            [24, 172, 174, 349, 188],
            [32, 153, 181, 415, 205],
            [40, 125, 197, 466, 240],
            [48, 96, 220, 480, 270],
            [52, 90, 237, 480, 270],
        ]
    ],
    "1052": [
        [
            [36, 198, 174, 351, 183],
            [44, 170, 187, 404, 205],
            [48, 151, 197, 440, 220],
            [52, 138, 201, 480, 248],
            [56, 95, 220, 480, 270],
        ]
    ],
    "1086": [
        [
            [12, 191, 174, 355, 187],
            [20, 168, 180, 413, 204],
            [28, 137, 204, 470, 255],
            [32, 123, 221, 480, 270],
            [36, 108, 241, 480, 270],
        ],
        [
            [195, 172, 170, 359, 185],
            [200, 164, 176, 390, 187],
            [205, 158, 181, 432, 200],
            [210, 125, 194, 475, 229],
            [215, 115, 210, 480, 268],
            [218, 96, 228, 480, 270],
        ],
    ],
}
methods = ["Original", "CLAHE", "Gamma 0.7", "Gamma + CLAHE"]


def roi(id, i):
    for k, e in enumerate(events[id]):
        if e[0][0] <= i <= e[-1][0]:
            t, *coords = zip(*e)
            return k + 1, np.array([np.interp(i, t, v) for v in coords]) / 0.3
    return 0, None


def overlap(a, b):
    if b is None:
        return 0.0
    x, y, u, v = a[:4]
    l, t, r, d = b
    inter = max(0, min(u, r) - max(x, l)) * max(0, min(v, d) - max(y, t))
    return inter / ((u - x) * (v - y) + (r - l) * (d - t) - inter)


def time(row):
    return int(row[0].split(".")[0]) / 1e6


def examine(id):
    rows = json.load(open(id + ".json"))
    start = time(rows[0])
    with open(id + ".csv", "w") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "frame",
                "source_us",
                "seconds",
                "approach",
                "reference_xyxy",
                "method",
                "score_max_floor_0.01",
                "boxes_at_0.25_xyxy_score",
                "max_reference_iou",
            ]
        )
        for i, row in enumerate(rows):
            k, ref = roi(id, i)
            for label, bs in zip(methods, row[1]):
                boxes = [b[:5] for b in bs if b[4] >= 0.25]
                w.writerow(
                    [
                        i,
                        row[0][:-4],
                        round(time(row) - start, 4),
                        k,
                        ref.round().tolist() if k else "",
                        label,
                        max([b[4] for b in bs], default=0),
                        boxes,
                        max([overlap(b, ref) for b in boxes], default=0) if k else "",
                    ]
                )
    for j, label in enumerate(methods):
        found = [
            i for i, row in enumerate(rows) if any(b[4] >= 0.25 for b in row[1][j])
        ]
        print(id, label, len(found), "total")
        for k, e in enumerate(events[id]):
            ii = range(e[0][0], e[-1][0] + 1)
            vals = [
                max(
                    [overlap(b, roi(id, i)[1]) for b in rows[i][1][j] if b[4] >= 0.25],
                    default=0,
                )
                for i in ii
            ]
            print(
                "window",
                k + 1,
                round(time(rows[ii[0]]) - start, 2),
                round(time(rows[ii[-1]]) - start, 2),
                "hits",
                [i for i, v in zip(ii, vals) if v >= 0.3],
                ">=.5",
                sum(v >= 0.5 for v in vals),
                "peak",
                round(
                    max(
                        [
                            b[4]
                            for i in ii
                            for b in rows[i][1][j]
                            if overlap(b, roi(id, i)[1]) >= 0.3
                        ],
                        default=0,
                    ),
                    3,
                ),
            )


if __name__ == "__main__":
    for id in sys.argv[1:]:
        examine(id)
