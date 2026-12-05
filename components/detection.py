from pathlib import Path

import numpy as np
from ultralytics import RTDETR, YOLO

from config import MODELS


def detector_files(name):
    return [Path(MODELS[name][1])]


def make_detector(config):
    name = config["detector"]
    backend, path = MODELS[name]
    for file in detector_files(name):
        if not file.is_file():
            raise FileNotFoundError(f"Missing detector file: {file}")
    model = (YOLO if backend == "yolo" else RTDETR)(str(path))
    person = [key for key, label in model.names.items() if label.strip().lower() == "person"]
    if len(person) != 1:
        raise ValueError(f"Expected one 'person' class in {path}, got {model.names}")
    options = dict(
        classes=person, conf=config["inference_conf"], imgsz=config["imgsz"],
        device=config["device"], max_det=config["max_detections"], verbose=False,
        save=False,
    )
    if backend == "yolo":
        options["iou"] = config["nms_iou"]

    def detect(frame):
        boxes = model.predict(frame, **options)[0].boxes.data.cpu().numpy()
        return clean_detections(boxes[:, :5], frame.shape[:2])

    return detect


def clean_detections(rows, shape):
    height, width = shape
    rows = rows[np.isfinite(rows).all(axis=1)].astype(np.float32, copy=False)
    rows[:, [0, 2]] = rows[:, [0, 2]].clip(0, width)
    rows[:, [1, 3]] = rows[:, [1, 3]].clip(0, height)
    return rows[(rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])]
