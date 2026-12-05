from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BOTSORT, BYTETracker

from config import GMC_METHODS, RUN, TRACKER_FIELDS


def make_tracker(config):
    args = {key: config[key] for key in TRACKER_FIELDS}
    if config["tracker"] == "bytetrack":
        return BYTETracker(SimpleNamespace(**args))

    model = config["reid_model"]
    if model is not None:
        if not Path(model).is_file():
            raise FileNotFoundError(f"Missing Re-ID model: {model}")
        model = str(Path(model).resolve())
    args.update(
        gmc_method=GMC_METHODS[config["gmc"]],
        with_reid=config["reid"] == "integrated", model=model, device=config["reid_device"],
        proximity_thresh=(RUN["proximity_thresh"] if model is None else config["proximity_thresh"]),
        appearance_thresh=config["appearance_thresh"],
    )
    return BOTSORT(SimpleNamespace(**args))


def update_tracker(tracker, detections, frame):
    boxes = np.column_stack((detections, np.zeros(len(detections), dtype=np.float32)))
    return tracker.update(Boxes(boxes, frame.shape[:2]), frame).reshape(-1, 8)
