"""End-to-end run on a synthetic video with a stub detector (no model download needed)."""
import csv
import os

import cv2
import numpy as np

from tvd.pipeline import Pipeline


class _Boxes:
    def __init__(self, xyxy, cls):
        self.xyxy = np.array(xyxy, dtype=float).reshape(-1, 4)
        self.cls = np.array(cls, dtype=float)


class _Result:
    names = {2: "car", 9: "traffic light"}

    def __init__(self, xyxy, cls):
        self.boxes = _Boxes(xyxy, cls)


class StubModel:
    """Pretends to be YOLO: finds the white 'car' and the coloured light we drew."""

    def __call__(self, frame, conf=0.35, verbose=False):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(gray == 255)
        boxes, cls = [[560, 20, 600, 100]], [9]
        if len(xs):
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            cls.append(2)
        return [_Result(boxes, cls)]


def make_video(path, frames=40):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for f in range(frames):
        img = np.zeros((480, 640, 3), np.uint8)
        cv2.circle(img, (580, 40), 15, (0, 0, 255), -1)           # red light
        y = 150 + f * 6
        img[y:y + 60, 200:280] = 255                                # car moving down
        w.write(img)
    w.release()


def test_pipeline_logs_red_light(tmp_path):
    video = str(tmp_path / "in.mp4")
    make_video(video)
    cfg = {"stop_line": [[0, 300], [640, 300]], "fps": 30, "metres_per_pixel": 0.01,
           "speed_limit_kmph": 200, "output_dir": str(tmp_path / "out")}
    events = Pipeline(cfg, model=StubModel()).run(video, save_video=str(tmp_path / "out.mp4"))

    assert [e["violation"] for e in events] == ["red_light"]
    rows = list(csv.DictReader(open(tmp_path / "out" / "violations.csv")))
    assert rows[0]["violation"] == "red_light"
    assert os.path.exists(rows[0]["snapshot"])
    assert os.path.getsize(tmp_path / "out.mp4") > 0
