"""Runs detection -> tracking -> signal state -> violation rules -> logging on a video."""
import cv2

from .logger import ViolationLogger
from .plates import read_plate
from .tracker import Tracker
from .traffic_light import SignalState, light_state
from .violations import ViolationChecker

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}
TRAFFIC_LIGHT = "traffic light"


class Pipeline:
    def __init__(self, config, model=None):
        self.cfg = config
        if model is None:
            from ultralytics import YOLO
            model = YOLO(config.get("model", "yolov8n.pt"))
        self.model = model
        self.tracker = Tracker()
        self.signal = SignalState()
        if config.get("signal_override"):
            self.signal.manual = config["signal_override"]
        self.checker = ViolationChecker(
            stop_line=tuple(map(tuple, config["stop_line"])),
            fps=config.get("fps", 30),
            metres_per_pixel=config.get("metres_per_pixel", 0.05),
            speed_limit_kmph=config.get("speed_limit_kmph", 50),
            allowed_direction=config.get("allowed_direction"),
        )
        self.logger = ViolationLogger(config.get("output_dir", "output"))
        self.conf = config.get("confidence", 0.35)

    def detect(self, frame):
        result = self.model(frame, conf=self.conf, verbose=False)[0]
        names = result.names
        vehicles, lights = [], []
        for box, cls in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
            label = names[int(cls)]
            if label in VEHICLE_CLASSES:
                vehicles.append((tuple(box), label))
            elif label == TRAFFIC_LIGHT:
                lights.append(tuple(box))
        return vehicles, lights

    def process_frame(self, frame, idx):
        vehicles, lights = self.detect(frame)

        for x1, y1, x2, y2 in lights:
            self.signal.update(light_state(frame[int(y1):int(y2), int(x1):int(x2)]))

        tracks = self.tracker.update(vehicles, idx)
        events = []
        for v in self.checker.check(tracks, self.signal.state, idx):
            x1, y1, x2, y2 = map(int, v.box)
            plate = read_plate(frame[max(0, y1):y2, max(0, x1):x2])
            events.append(self.logger.log(v, frame, plate))
        return tracks, events

    def annotate(self, frame, tracks):
        (ax, ay), (bx, by) = self.checker.stop_line
        colour = {"red": (0, 0, 255), "green": (0, 200, 0), "yellow": (0, 200, 255)}.get(
            self.signal.state, (200, 200, 200))
        cv2.line(frame, (int(ax), int(ay)), (int(bx), int(by)), colour, 3)
        cv2.putText(frame, f"signal: {self.signal.state}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, colour, 2)
        flagged = {tid for tid, _ in self.checker.reported}
        for t in tracks:
            x1, y1, x2, y2 = map(int, t.box)
            c = (0, 0, 255) if t.id in flagged else (255, 200, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
            cv2.putText(frame, f"{t.cls} #{t.id}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        return frame

    def run(self, source, save_video=None, show=False, max_frames=None):
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not cap.isOpened():
            raise IOError(f"cannot open video source {source}")
        writer = None
        idx, all_events = 0, []
        try:
            while True:
                ok, frame = cap.read()
                if not ok or (max_frames and idx >= max_frames):
                    break
                tracks, events = self.process_frame(frame, idx)
                all_events += events
                out = self.annotate(frame, tracks)
                if save_video:
                    if writer is None:
                        h, w = out.shape[:2]
                        writer = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 self.cfg.get("fps", 30), (w, h))
                    writer.write(out)
                if show:
                    cv2.imshow("traffic violations", out)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                idx += 1
        finally:
            cap.release()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()
            self.logger.close()
        return all_events
