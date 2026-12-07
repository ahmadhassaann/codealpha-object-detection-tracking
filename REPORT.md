# Object Detection and Tracking — Run Report

The project processed the OpenCV sample video using YOLO11n for detection and ByteTrack for tracking. The run used CPU inference at a size of 640 and exported an annotated MP4. [OpenCV sample input](https://github.com/opencv/opencv/blob/master/samples/data/vtest.avi)

The tracker processed 795 frames and assigned 41 distinct track IDs. The count measures IDs assigned over the run. The exported video was reopened and verified to contain all 795 frames. The screenshots show bounding boxes, confidence scores, track IDs, and the active track count.

- [Frame at 3 seconds](results/04-object-tracking-03s.png)
- [Frame at 7 seconds](results/04-object-tracking-07s.png)
- [Frame at 12 seconds](results/04-object-tracking-12s.png)
- [Annotated video](results/04-tracked.mp4) and [run log](results/04-tracking.log)

See the [installation and run commands](README.md).
