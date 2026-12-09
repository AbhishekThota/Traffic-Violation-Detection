import numpy as np

from tvd.tracker import Tracker, iou
from tvd.traffic_light import SignalState, light_state
from tvd.violations import ViolationChecker, crossed, estimate_speed_kmph

LINE = ((0, 100), (400, 100))


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_tracker_keeps_id_while_moving():
    tr = Tracker()
    ids = set()
    for f in range(10):
        y = 10 + f * 8
        tracks = tr.update([((50, y, 100, y + 40), "car")], f)
        ids.add(tracks[0].id)
    assert ids == {1}
    assert len(tracks[0].history) == 10


def test_tracker_separates_two_vehicles_and_drops_lost():
    tr = Tracker(max_missed=2)
    tr.update([((0, 0, 40, 40), "car"), ((200, 0, 240, 40), "bus")], 0)
    assert len(tr.tracks) == 2
    for f in range(1, 5):
        tr.update([((0, 0, 40, 40), "car")], f)
    assert [t.cls for t in tr.tracks.values()] == ["car"]


def test_crossed():
    assert crossed((50, 90), (50, 110), LINE)
    assert not crossed((50, 80), (50, 95), LINE)


def test_speed_estimate():
    # 10 px/frame at 30 fps, 0.05 m/px -> 15 m/s -> 54 km/h
    hist = [(f, (0, f * 10)) for f in range(10)]
    assert round(estimate_speed_kmph(hist, 30, 0.05)) == 54


def solid(bgr):
    img = np.zeros((60, 30, 3), np.uint8)
    img[20:40, 5:25] = bgr
    return img


def test_light_colour():
    assert light_state(solid((0, 0, 255))) == "red"
    assert light_state(solid((0, 255, 0))) == "green"
    assert light_state(solid((0, 220, 255))) == "yellow"
    assert light_state(np.zeros((60, 30, 3), np.uint8)) == "unknown"


def test_signal_smoothing():
    s = SignalState(window=5)
    for r in ["red", "red", "green", "red", "unknown"]:
        s.update(r)
    assert s.state == "red"


def run_vehicle(checker, signal, ys, speed_limit=None):
    tr = Tracker()
    found = []
    for f, y in enumerate(ys):
        tracks = tr.update([((100, y - 40, 160, y), "car")], f)
        found += checker.check(tracks, signal, f)
    return found


def test_red_light_violation_reported_once():
    c = ViolationChecker(LINE, speed_limit_kmph=999)
    v = run_vehicle(c, "red", range(60, 160, 5))
    assert [x.kind for x in v] == ["red_light"]


def test_no_violation_on_green():
    c = ViolationChecker(LINE, speed_limit_kmph=999)
    assert run_vehicle(c, "green", range(60, 160, 5)) == []


def test_over_speed():
    c = ViolationChecker(LINE, fps=30, metres_per_pixel=0.05, speed_limit_kmph=40)
    v = run_vehicle(c, "green", range(0, 400, 20))     # 20 px/frame -> 108 km/h
    assert any(x.kind == "over_speed" for x in v)


def test_wrong_way():
    c = ViolationChecker(LINE, speed_limit_kmph=999, allowed_direction="down")
    v = run_vehicle(c, "green", range(300, 100, -10))
    assert any(x.kind == "wrong_way" for x in v)
