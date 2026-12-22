import sys
from filter_b1 import RoadFilter
from review import roi, overlap
import csv, json

rows = list(csv.DictReader(open("drive_predictions.csv")))
assert len(rows) == 699
with open("filtered.csv", "w") as out:
    w = csv.writer(out)
    w.writerow(
        [
            "scene",
            "frame",
            "time_s",
            "event",
            "raw",
            "road",
            "confirmed",
            "raw_match",
            "road_match",
            "confirmed_match",
            "xyxy_score",
        ]
    )
    for s in ["1022", "1052", "1086"]:
        gate = RoadFilter()
        for r in rows:
            if r["scene"] != s:
                continue
            i = int(r["frame"])
            t = float(r["time_s"])
            k, ref = roi(s, i)
            raw = json.loads(r["xyxy_score"])
            road, kept = gate.step(raw, 1600, 900, t)
            sets = [raw, road, kept]
            w.writerow(
                [
                    s,
                    i,
                    t,
                    k,
                    *map(len, sets),
                    *[
                        int(any(overlap(b, ref) >= 0.5 for b in boxes))
                        for boxes in sets
                    ],
                    json.dumps(kept),
                ]
            )
a = list(csv.DictReader(open("filtered.csv")))
for m in ["raw", "road", "confirmed"]:
    print(
        m,
        sum(int(x[m + "_match"]) for x in a),
        sum(x["event"] == "0" and int(x[m]) > 0 for x in a),
    )
    for s, k in [("1022", "1"), ("1052", "1"), ("1086", "1"), ("1086", "2")]:
        hits = [
            x for x in a if x["scene"] == s and x["event"] == k and int(x[m + "_match"])
        ]
        print(s, k, len(hits), hits[0]["time_s"] if hits else "-")
for r in csv.DictReader(open(sys.argv[1])):
    if r["model"] == "3" and int(r["boxes"]):
        print(r["image"], gate.on_road(json.loads(r["xyxy_conf"])[0], 2048, 1536))
