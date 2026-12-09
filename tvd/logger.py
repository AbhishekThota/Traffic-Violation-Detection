"""Save each violation as a CSV row plus a snapshot image."""
import csv
import os
from datetime import datetime

import cv2

FIELDS = ["time", "frame", "track_id", "violation", "detail", "plate", "snapshot"]


class ViolationLogger:
    def __init__(self, out_dir="output"):
        self.out_dir = out_dir
        os.makedirs(os.path.join(out_dir, "snapshots"), exist_ok=True)
        self.csv_path = os.path.join(out_dir, "violations.csv")
        new = not os.path.exists(self.csv_path)
        self._f = open(self.csv_path, "a", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        if new:
            self._w.writeheader()

    def log(self, violation, frame_bgr, plate=None):
        x1, y1, x2, y2 = map(int, violation.box)
        snap = frame_bgr.copy()
        cv2.rectangle(snap, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(snap, violation.kind, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        name = f"f{violation.frame:06d}_id{violation.track_id}_{violation.kind}.jpg"
        path = os.path.join(self.out_dir, "snapshots", name)
        cv2.imwrite(path, snap)

        row = {"time": datetime.now().isoformat(timespec="seconds"), "frame": violation.frame,
               "track_id": violation.track_id, "violation": violation.kind,
               "detail": violation.detail, "plate": plate or "", "snapshot": path}
        self._w.writerow(row)
        self._f.flush()
        return row

    def close(self):
        self._f.close()
