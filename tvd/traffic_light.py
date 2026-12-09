"""Work out whether a traffic light is red, yellow or green.

COCO-trained YOLO finds 'traffic light' boxes but not their colour, so the
colour is read from the crop in HSV space: count bright, saturated pixels in
each hue band and pick the band with the most.
"""
import cv2
import numpy as np

# OpenCV hue runs 0-179. Red wraps around both ends.
HUE_BANDS = {
    "red": [(0, 10), (160, 179)],
    "yellow": [(15, 35)],
    "green": [(40, 95)],
}


def light_state(crop_bgr, min_fraction=0.02):
    """Return 'red', 'yellow', 'green' or 'unknown'."""
    if crop_bgr is None or crop_bgr.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    lit = (s > 90) & (v > 120)          # ignore the dark housing and pale glare

    counts = {}
    for name, bands in HUE_BANDS.items():
        mask = np.zeros_like(lit)
        for lo, hi in bands:
            mask |= (h >= lo) & (h <= hi)
        counts[name] = int(np.count_nonzero(mask & lit))

    best = max(counts, key=counts.get)
    if counts[best] < min_fraction * lit.size:
        return "unknown"
    return best


class SignalState:
    """Smooths the per-frame reading so one noisy frame doesn't flip the light."""

    def __init__(self, window=5):
        self.window = window
        self.recent = []
        self.manual = None

    def update(self, reading):
        if reading != "unknown":
            self.recent.append(reading)
            del self.recent[:-self.window]

    @property
    def state(self):
        if self.manual:
            return self.manual
        if not self.recent:
            return "unknown"
        return max(set(self.recent), key=self.recent.count)
