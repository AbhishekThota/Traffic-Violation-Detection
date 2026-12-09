"""Command-line entry point.

    python main.py --source traffic.mp4 --config configs/junction.json --save out.mp4
    python main.py --source 0 --show            # webcam
"""
import argparse
import json

from tvd.pipeline import Pipeline


def main():
    ap = argparse.ArgumentParser(description="Detect traffic violations in a video")
    ap.add_argument("--source", required=True, help="video file, RTSP URL or webcam index")
    ap.add_argument("--config", default="configs/junction.json")
    ap.add_argument("--save", help="write the annotated video here")
    ap.add_argument("--show", action="store_true", help="display frames while processing")
    ap.add_argument("--signal", choices=["red", "green", "yellow"],
                    help="force the signal state (use when the light is not in view)")
    ap.add_argument("--max-frames", type=int)
    args = ap.parse_args()

    with open(args.config) as f:
        config = json.load(f)
    if args.signal:
        config["signal_override"] = args.signal

    events = Pipeline(config).run(args.source, save_video=args.save, show=args.show,
                                  max_frames=args.max_frames)
    print(f"{len(events)} violation(s) logged to {config.get('output_dir', 'output')}/violations.csv")
    for e in events:
        print(f"  frame {e['frame']:>5}  #{e['track_id']:<4} {e['violation']:<11} {e['detail']}  plate={e['plate'] or '-'}")


if __name__ == "__main__":
    main()
