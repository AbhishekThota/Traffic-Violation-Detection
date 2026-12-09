"""A small IoU + centroid tracker.

YOLO gives boxes per frame with no identity. To tell whether *the same*
vehicle crossed the stop line, or how fast it moved, each box needs an ID that
stays the same across frames. This matches new boxes to existing tracks by
IoU (falling back to centroid distance) and keeps each track's position history.
"""
from dataclasses import dataclass, field

import numpy as np


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def centroid(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


@dataclass
class Track:
    id: int
    box: tuple
    cls: str
    history: list = field(default_factory=list)   # [(frame_idx, (cx, bottom_y))]
    missed: int = 0

    @property
    def anchor(self):
        """Bottom-centre of the box: the point where the vehicle touches the road."""
        return ((self.box[0] + self.box[2]) / 2, self.box[3])


class Tracker:
    def __init__(self, iou_threshold=0.3, max_distance=80, max_missed=10):
        self.iou_threshold = iou_threshold
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections, frame_idx):
        """detections: list of (box(x1,y1,x2,y2), class_name). Returns active tracks."""
        unmatched = list(range(len(detections)))
        track_ids = list(self.tracks)

        # Greedy matching: best IoU pairs first.
        pairs = []
        for tid in track_ids:
            for di in unmatched:
                score = iou(self.tracks[tid].box, detections[di][0])
                if score >= self.iou_threshold:
                    pairs.append((score, tid, di))
        pairs.sort(reverse=True)

        matched_tracks, matched_dets = set(), set()
        for _, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)

        # Fallback for fast movers with no overlap: nearest centroid.
        for tid in track_ids:
            if tid in matched_tracks:
                continue
            tc = np.array(centroid(self.tracks[tid].box))
            best, best_d = None, self.max_distance
            for di in unmatched:
                if di in matched_dets or detections[di][1] != self.tracks[tid].cls:
                    continue
                d = np.linalg.norm(tc - np.array(centroid(detections[di][0])))
                if d < best_d:
                    best, best_d = di, d
            if best is not None:
                matched_tracks.add(tid)
                matched_dets.add(best)
                pairs.append((0, tid, best))

        for _, tid, di in pairs:
            if tid in matched_tracks and di in matched_dets:
                t = self.tracks[tid]
                t.box, t.missed = tuple(detections[di][0]), 0

        for tid in track_ids:
            if tid not in matched_tracks:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]

        for di, (box, cls) in enumerate(detections):
            if di not in matched_dets:
                self.tracks[self._next_id] = Track(self._next_id, tuple(box), cls)
                self._next_id += 1

        active = [t for t in self.tracks.values() if t.missed == 0]
        for t in active:
            t.history.append((frame_idx, t.anchor))
            del t.history[:-60]
        return active
