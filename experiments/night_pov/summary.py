from review import csv, events, json, methods, overlap, roi, time


def summary():
    rowsout = []
    for id in events:
        a = json.load(open(id + ".json"))
        c = json.load(open(id + "crop.json"))
        assert len(a) == len(c)
        for i, r in enumerate(a):
            r[1].append(c[i])
        for j, m in enumerate(methods + ["Road crop"]):
            found = [(i, b) for i, r in enumerate(a) for b in r[1][j] if b[4] >= 0.25]
            hits = []
            peaks = []
            for k, e in enumerate(events[id]):
                ix = range(e[0][0], e[-1][0] + 1)
                scores = [
                    (i, b[4])
                    for i in ix
                    for b in a[i][1][j]
                    if overlap(b, roi(id, i)[1]) >= 0.3
                ]
                hits.append(len(set(i for i, v in scores if v >= 0.25)))
                peaks.append(round(max([v for i, v in scores], default=0), 3))
            line = [
                id,
                m,
                len(a),
                len(set(i for i, b in found)),
                len(found),
                sum(b[3] - b[1] > 810 for i, b in found),
                hits,
                peaks,
            ]
            print(line)
            rowsout.append(line)
        with open(id + "-crop.csv", "w") as out:
            w = csv.writer(out)
            w.writerow(
                ["frame", "seconds", "crop_top_score_floor_0.01", "xyxy_score_at_0.25"]
            )
            for i, r in enumerate(c):
                w.writerow(
                    [
                        i,
                        round(time(a[i]) - time(a[0]), 4),
                        max([b[4] for b in r], default=0),
                        [b[:5] for b in r if b[4] >= 0.25],
                    ]
                )
    with open("summary.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "scene",
                "method",
                "frames",
                "positive_frames",
                "boxes",
                "boxes_over_90pct_height",
                "matched_frames_per_approach",
                "best_matching_scores_per_approach",
            ]
        )
        w.writerows(rowsout)


summary()
