import csv
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import motmetrics as mm
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics.utils.metrics import bbox_ioa


METRIC_NAMES = (
    "ground_truth_count", "map50", "map50_95", "precision50", "recall50",
    "idf1", "id_switches", "recovery_attempts", "id_recovery_accuracy",
    "identity_idf1", "identity_recovery_accuracy", "absolute_count_error", "percent_count_error",
)


def read_annotations(path):
    annotations = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        expected = {"frame", "person_id", "x", "y", "width", "height"}
        if not expected.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected columns {', '.join(sorted(expected))}")
        for row in reader:
            try:
                frame, person = int(row["frame"]), int(row["person_id"])
                x, y, w, h = (float(row[key]) for key in ("x", "y", "width", "height"))
                box = [x, y, x + w, y + h]
                if (frame < 1 or person < 1 or person > 2**53 or min(x, y) < 0
                        or min(w, h) <= 0 or not np.isfinite(box).all()
                        or person in annotations[frame]):
                    raise ValueError("Invalid annotation or repeated person ID in a frame")
                annotations[frame][person] = box
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}, row {reader.line_num}: {error}") from error
    return annotations


def xywh(box):
    x1, y1, x2, y2 = map(float, box)
    return [x1, y1, x2 - x1, y2 - y1]


def detection_metrics(frames, truth, confidence):
    images = [{"id": number} for number in range(1, len(frames) + 1)]
    categories = [{"id": 1, "name": "person"}]
    expected, predicted = [], []
    for number, (frame, people) in enumerate(zip(frames, truth), start=1):
        for box in people.values():
            bbox = xywh(box)
            expected.append({
                "id": len(expected) + 1, "image_id": number, "category_id": 1,
                "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0,
            })
        for row in frame["detections"]:
            predicted.append({
                "image_id": number, "category_id": 1, "bbox": xywh(row[:4]), "score": float(row[4]),
            })

    with redirect_stdout(StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = {"info": {}, "images": images, "categories": categories, "annotations": expected}
        ground_truth.createIndex()
        if predicted:
            detections = ground_truth.loadRes(predicted)
        else:
            detections = COCO()
            detections.dataset = {"images": images, "categories": categories, "annotations": []}
            detections.createIndex()
        evaluation = COCOeval(ground_truth, detections, "bbox")
        evaluation.evaluate()
        evaluation.accumulate()

    precision = evaluation.eval["precision"][:, :, 0, 0, -1]
    matches = total = 0
    for image in evaluation.evalImgs[:len(frames)]:  # first category and COCO "all" area
        if image is not None:
            use = (np.array(image["dtScores"]) >= confidence) & ~image["dtIgnore"][0]
            total += int(use.sum())
            matches += int(np.count_nonzero(image["dtMatches"][0, use]))
    return {
        "map50": float(precision[0].mean()) if expected else None,
        "map50_95": float(precision.mean()) if expected else None,
        "precision50": matches / total if total else None,
        "recall50": matches / len(expected) if expected else None,
    }


def tracking_metrics(frames, truth, settings, identities=False):
    accumulator = mm.MOTAccumulator(auto_id=False)
    for number, (frame, people) in enumerate(zip(frames, truth), start=1):
        tracks = frame["tracks"]
        ids = frame["identity_ids"] if identities else tracks[:, 4].astype(int).tolist()
        iou = bbox_ioa(np.asarray(list(people.values())).reshape(-1, 4), tracks[:, :4], iou=True)
        distances = np.where(iou >= settings["mot_iou"], 1 - iou, np.nan)
        accumulator.update(list(people), ids, distances, frameid=number)

    scores = mm.metrics.create().compute(accumulator, metrics=["idf1", "num_switches"]).iloc[0]
    events = accumulator.mot_events
    matched = events[events["Type"].isin(("MATCH", "SWITCH"))]
    assignments = {
        (number, int(row.OId)): int(row.HId) for (number, _), row in matched.iterrows()
    }
    last_seen = {}
    attempts = recovered = 0
    for number, people in enumerate(truth, start=1):
        for person in people:
            previous = last_seen.get(person)
            if previous is not None and number - previous - 1 >= settings["recovery_gap"]:
                original = assignments.get((previous, person))
                if original is not None:
                    attempts += 1
                    recovered += assignments.get((number, person)) == original
            last_seen[person] = number
    return {
        "idf1": float(scores["idf1"]) if np.isfinite(scores["idf1"]) else None,
        "id_switches": int(scores["num_switches"]),
        "recovery_attempts": attempts,
        "id_recovery_accuracy": recovered / attempts if attempts else None,
    }


def evaluate(result, annotations, config, settings):
    if annotations is None:
        return {}
    if not 0 < settings["mot_iou"] <= 1 or settings["recovery_gap"] < 1:
        raise ValueError("Expected 0 < mot_iou <= 1 and recovery_gap >= 1")
    if max(annotations, default=0) > result["frame_count"]:
        raise ValueError("Annotation frame exceeds decoded frame count")
    for people in annotations.values():
        if any(box[2] > result["width"] or box[3] > result["height"] for box in people.values()):
            raise ValueError("Annotation box exceeds frame dimensions")

    truth = [annotations.get(number, {}) for number in range(1, result["frame_count"] + 1)]
    count = len({person for people in truth for person in people})
    error = abs(result["selected_count"] - count)
    metrics = {
        **detection_metrics(result["frames"], truth, config["confidence"]),
        **tracking_metrics(result["frames"], truth, settings),
        "ground_truth_count": count,
        "absolute_count_error": error,
        "percent_count_error": 100 * error / count if count else None,
    }
    if config["counting"] == "identities":
        identities = tracking_metrics(result["frames"], truth, settings, identities=True)
        metrics["identity_idf1"] = identities["idf1"]
        metrics["identity_recovery_accuracy"] = identities["id_recovery_accuracy"]
    return metrics
