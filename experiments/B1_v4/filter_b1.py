"""Causal B1 filtering for a fixed forward-facing camera. Input xyxy + confidence."""

from collections import deque
import argparse
import cv2
import numpy as np


class RoadFilter:
    def __init__(self, horizon=0.53, window=0.24, min_gap=0.055):
        if not 0 < horizon < 1 or not 0 < min_gap < window:
            raise ValueError("Invalid road or timing parameters")
        self.horizon = horizon
        self.window = window
        self.min_gap = min_gap
        self.history = deque()

    def polygon(self, w, h):
        return np.int32(
            [
                [0.34 * w, self.horizon * h],
                [0.66 * w, self.horizon * h],
                [w - 1, h - 1],
                [0, h - 1],
            ]
        )

    def on_road(self, b, w, h):
        x, y, u, v = b[:4]
        return (
            cv2.pointPolygonTest(
                self.polygon(w, h), (float((x + u) / 2), float((y + v) / 2)), False
            )
            >= 0
        )

    @staticmethod
    def same(a, b):
        x, y, u, v = a[:4]
        l, t, r, d = b[:4]
        wa = u - x
        wb = r - l
        return (
            min(wa, wb) >= 0.5 * max(wa, wb)
            and min(u, r) - max(x, l) >= 0.55 * min(wa, wb)
            and -0.028 <= (y + v - t - d) / 2 <= 0.12
        )

    def step(self, boxes, w, h, seconds):
        if self.history and seconds <= self.history[-1][0]:
            self.history.clear()
        while self.history and seconds - self.history[0][0] > self.window:
            self.history.popleft()
        road = [b for b in boxes if self.on_road(b, w, h)]
        current = [[x / w, y / h, u / w, v / h] for x, y, u, v, *_ in road]
        confirmed = [
            b
            for b, a in zip(road, current)
            if any(
                seconds - t >= self.min_gap and any(self.same(a, p) for p in previous)
                for t, previous in self.history
            )
        ]
        self.history.append((seconds, current))
        return road, confirmed


def process(weights, video, output, horizon):
    from ultralytics import YOLO

    model = YOLO(weights)
    camera = cv2.VideoCapture(video)
    fps = camera.get(5)
    if not camera.isOpened() or fps < 5:
        raise ValueError("Use continuous video at 5 fps or higher")
    w, h = int(camera.get(3)), int(camera.get(4))
    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise OSError(output)
    gate = RoadFilter(horizon)
    i = 0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            raw = model.predict(frame, imgsz=640, conf=0.25, iou=0.5, verbose=False)[
                0
            ].boxes.data.tolist()
            _, kept = gate.step(raw, w, h, i / fps)
            cv2.polylines(frame, [gate.polygon(w, h)], True, (198, 182, 30), 1)
            for x, y, u, v, score, *_ in kept:
                cv2.rectangle(
                    frame, (int(x), int(y)), (int(u), int(v)), (20, 205, 255), 3
                )
                cv2.putText(
                    frame,
                    f"Bump {score:.2f}",
                    (int(x), max(22, int(y) - 6)),
                    0,
                    0.7,
                    (20, 205, 255),
                    2,
                )
            writer.write(frame)
            i += 1
    finally:
        writer.release()
        camera.release()
    if not i:
        raise ValueError("No frames decoded")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["weights", "video", "output"]:
        p.add_argument(key)
    p.add_argument("--horizon", type=float, default=0.53)
    args = p.parse_args()
    process(**vars(args))
