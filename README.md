# Traffic Violation Detection

Reads traffic video (a file, RTSP camera or webcam), finds vehicles with YOLOv8, tracks them across frames, and logs three kinds of violations with a snapshot and the number plate where it can be read:

- **Red-light jumping**: crossing the stop line while the signal is red
- **Over-speeding**: speed estimated from movement between frames
- **Wrong-way driving**: moving against the configured direction of traffic

## How it works

```
frame -> YOLOv8 (vehicles + traffic lights) -> tracker -> signal colour -> rules -> plate + log
```

1. **Detection**: `yolov8n.pt` (COCO) finds cars, motorcycles, buses, trucks and traffic lights.
2. **Tracking** (`tvd/tracker.py`): a small IoU tracker, with a centroid-distance fallback, gives each vehicle an ID that stays the same across frames and keeps its position history. I wrote it myself rather than using DeepSORT, so the logic is easy to follow.
3. **Signal state** (`tvd/traffic_light.py`): the traffic-light crop is converted to HSV and lit red, yellow or green pixels are counted. The reading is smoothed over the last few frames so one bad frame doesn't flip it. If the light isn't in the camera's view, pass `--signal red`.
4. **Rules** (`tvd/violations.py`):
   - stop-line crossing uses the sign of a cross product to see which side of the line the vehicle's bottom-centre is on
   - speed = distance moved in pixels × metres-per-pixel ÷ time
   - each vehicle is reported once per rule
5. **Plates** (`tvd/plates.py`): OpenCV edge and contour search for a plate-shaped rectangle in the lower part of the vehicle box, then EasyOCR reads it, if installed.
6. **Logging** (`tvd/logger.py`): one row per violation in `output/violations.csv` and an annotated snapshot in `output/snapshots/`.

## Run it

```bash
pip install -r requirements.txt
python main.py --source traffic.mp4 --config configs/junction.json --save annotated.mp4
python main.py --source 0 --show          # webcam, press q to quit
```

YOLOv8 weights download automatically the first time.

### Setting up a camera

Edit `configs/junction.json` for each camera:

| key | meaning |
|---|---|
| `stop_line` | two pixel points `[[x1, y1], [x2, y2]]` along the stop line |
| `metres_per_pixel` | measure a known distance on the road (e.g. lane markings) and divide by its length in pixels |
| `speed_limit_kmph` | speed limit for that road |
| `allowed_direction` | `"down"` or `"up"`, the direction traffic should move on screen, or `null` to skip the wrong-way check |
| `fps` | frame rate of the video |

## Tests

```bash
pytest
```

The tests cover the tracker, line crossing, speed estimation, light colour and each rule. They also include an end-to-end run on a generated video with a stub detector, so they need no model download.

## Limitations

- Speed uses a single metres-per-pixel factor, so it's only accurate when the camera looks fairly straight down the road. A perspective transform (homography) would fix this.
- Plate reading depends on resolution; far-away vehicles often won't give a readable plate.
- The COCO model isn't trained on Indian traffic specifically. Fine-tuning on an Indian dataset (e.g. IDD) would improve detection of autos and two-wheelers.
