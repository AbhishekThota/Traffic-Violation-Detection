"""Violation rules applied to tracked vehicles.

- Red-light jump: the vehicle's bottom-centre crosses the stop line while the
  signal is red.
- Over-speeding: speed estimated from how far the vehicle moved (pixels converted
  to metres with a calibration factor) over a number of frames.
- Wrong-way driving: the vehicle moves against the allowed direction of travel.
"""
from dataclasses import dataclass


@dataclass
class Violation:
    track_id: int
    kind: str
    frame: int
    detail: str
    box: tuple


def side_of_line(point, line):
    """>0 on one side of the line, <0 on the other (sign of the cross product)."""
    (x1, y1), (x2, y2) = line
    px, py = point
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def crossed(prev, curr, line):
    """True if the segment prev->curr goes from the 'before' side to the 'after' side."""
    a, b = side_of_line(prev, line), side_of_line(curr, line)
    return a < 0 <= b or a > 0 >= b


def estimate_speed_kmph(history, fps, metres_per_pixel, min_frames=5):
    """Average speed over the recorded history."""
    if len(history) < min_frames:
        return None
    (f0, (x0, y0)), (f1, (x1, y1)) = history[0], history[-1]
    if f1 == f0:
        return None
    pixels = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    seconds = (f1 - f0) / fps
    return pixels * metres_per_pixel / seconds * 3.6


class ViolationChecker:
    def __init__(self, stop_line, fps=30, metres_per_pixel=0.05, speed_limit_kmph=50,
                 allowed_direction=None):
        """
        stop_line: ((x1, y1), (x2, y2)) in pixel coordinates.
        allowed_direction: 'down' or 'up' (screen direction traffic should move), or None.
        """
        self.stop_line = stop_line
        self.fps = fps
        self.metres_per_pixel = metres_per_pixel
        self.speed_limit = speed_limit_kmph
        self.allowed_direction = allowed_direction
        self.reported = set()   # (track_id, kind): each vehicle reported once per rule

    def _report(self, track, kind, frame, detail):
        key = (track.id, kind)
        if key in self.reported:
            return None
        self.reported.add(key)
        return Violation(track.id, kind, frame, detail, track.box)

    def check(self, tracks, signal_state, frame):
        found = []
        for t in tracks:
            if len(t.history) < 2:
                continue
            prev, curr = t.history[-2][1], t.history[-1][1]

            if signal_state == "red" and crossed(prev, curr, self.stop_line):
                v = self._report(t, "red_light", frame, "crossed stop line on red")
                if v:
                    found.append(v)

            speed = estimate_speed_kmph(t.history[-15:], self.fps, self.metres_per_pixel)
            if speed is not None and speed > self.speed_limit:
                v = self._report(t, "over_speed", frame, f"{speed:.0f} km/h (limit {self.speed_limit})")
                if v:
                    found.append(v)

            if self.allowed_direction and len(t.history) >= 10:
                dy = t.history[-1][1][1] - t.history[-10][1][1]
                wrong = (self.allowed_direction == "down" and dy < -40) or \
                        (self.allowed_direction == "up" and dy > 40)
                if wrong:
                    v = self._report(t, "wrong_way", frame, "moving against traffic")
                    if v:
                        found.append(v)
        return found
