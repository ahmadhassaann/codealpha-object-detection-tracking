"""Detect and track COCO objects in a webcam stream or video file."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

WINDOW = "CodeAlpha Object Tracking"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, help="Webcam index (default: 0)")
    source.add_argument("--video", type=Path, help="Path to a local video")
    parser.add_argument("--weights", default="yolo11n.pt", help="YOLO detection weights")
    parser.add_argument("--device", default="cpu", help="Inference device, such as cpu or 0 for CUDA")
    parser.add_argument("--size", type=int, default=640, help="Inference size, a multiple of 32")
    parser.add_argument("--confidence", type=float, default=0.1, help="Detection threshold from 0 to 1")
    parser.add_argument("--output", type=Path, help="Save annotated frames to an MP4 file")
    parser.add_argument("--no-preview", action="store_true", help="Process without opening a window")
    args = parser.parse_args()

    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be nonnegative")
    if args.size < 32 or args.size % 32:
        parser.error("--size must be a positive multiple of 32")
    if not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1")
    if args.video is not None and not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if args.output is not None:
        if args.output.suffix.lower() != ".mp4":
            parser.error("--output must end in .mp4")
        if args.video is not None and (
            args.video.resolve() == args.output.resolve()
            or (args.output.exists() and args.video.samefile(args.output))
        ):
            parser.error("Choose an output path different from the input video")
    return parser, args


def annotate(result, cv2, frame_rate):
    frame = result.plot(color_mode="instance")
    boxes = result.boxes
    ids = set()
    if boxes is not None and boxes.id is not None:
        ids = set(boxes.id.int().cpu().tolist())

    message = f"{len(ids)} active tracks | {frame_rate:.1f} FPS"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.35, min(0.65, frame.shape[1] / 450))
    (width, height), baseline = cv2.getTextSize(message, font, scale, 1)
    top = max(0, frame.shape[0] - height - baseline - 14)
    cv2.rectangle(frame, (0, top), (width + 14, frame.shape[0] - 1), (28, 28, 28), -1)
    cv2.putText(frame, message, (7, top + height + 4), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return frame, ids


def process_video(args, cv2, load_model, temporary_output=None):
    source = str(args.video) if args.video is not None else (args.camera or 0)
    capture = cv2.VideoCapture(source)
    writer = None
    window_opened = False
    seen_ids = set()
    processed = 0
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video source: {source}")
        available, frame = capture.read()
        if not available:
            raise OSError(f"No readable frames in video source: {source}")

        model = load_model(args.weights)
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = 30.0
        start = perf_counter()

        while available:
            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml", conf=args.confidence,
                imgsz=args.size, device=args.device, verbose=False,
            )[0]
            processed += 1
            current_fps = processed / max(perf_counter() - start, 1e-6)
            marked, frame_ids = annotate(result, cv2, current_fps)
            seen_ids.update(frame_ids)

            if temporary_output is not None:
                if writer is None:
                    height, width = marked.shape[:2]
                    codec = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(temporary_output), codec, source_fps, (width, height))
                    if not writer.isOpened():
                        raise OSError("OpenCV could not start writing the MP4")
                writer.write(marked)

            if not args.no_preview:
                cv2.imshow(WINDOW, marked)
                window_opened = True
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break

            available, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if window_opened:
            cv2.destroyAllWindows()

    return processed, len(seen_ids)


def run(args, cv2, load_model):
    if args.output is None:
        return process_video(args, cv2, load_model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary_dir:
        temporary_output = Path(temporary_dir) / "annotated.mp4"
        summary = process_video(args, cv2, load_model, temporary_output)
        if not temporary_output.is_file() or temporary_output.stat().st_size == 0:
            raise OSError("OpenCV produced an empty MP4")
        temporary_output.replace(args.output)
    print(f"Saved annotated video to {args.output}")
    return summary


def main():
    parser, args = parse_args()
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as error:
        parser.exit(1, f"Error: {error}. Install dependencies with python -m pip install -r requirements.txt\n")

    try:
        frames, tracks = run(args, cv2, YOLO)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Tracking interrupted.\n")
    print(f"Processed {frames} frames and assigned {tracks} distinct track IDs.")


if __name__ == "__main__":
    main()
