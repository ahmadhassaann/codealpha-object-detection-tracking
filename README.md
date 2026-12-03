# Object Detection and Tracking

OpenCV reads consecutive frames from a webcam or video file. Pretrained YOLO11n detects objects from the COCO classes. ByteTrack associates detections across frames and assigns track IDs. The preview displays bounding boxes, class names, confidence scores, assigned IDs, the active track count and processing FPS.

## Install

Use Python 3.10–3.12 in an environment of your choice. From this folder, run:

```powershell
python -m pip install -r requirements.txt
```

The first run downloads `yolo11n.pt`. For offline use, have the dependencies installed and pass the path to the downloaded detection weights with `--weights`.

## Run

| Input or output | Command |
| --- | --- |
| Default webcam | `python track.py` |
| Another webcam | `python track.py --camera 1` |
| Local video | `python track.py --video clip.mp4` |
| MP4 export without preview | `python track.py --video clip.mp4 --output output/tracked.mp4 --no-preview` |

Press **Q** or **Esc** to stop the preview. The exported MP4 contains the annotated frames at the source's reported FPS, or 30 FPS if the source does not report one. It contains video only. For a CPU with limited throughput, try `--size 416`. Run `python track.py --help` for all options.

A track ID labels an object within one run. Long occlusions or an object leaving and reentering the frame can produce a new ID.

- [Ultralytics YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/)

See the [run report](REPORT.md) for screenshots and results.
