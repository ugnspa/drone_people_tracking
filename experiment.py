import csv
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from uuid import uuid4

from components.detection import detector_files
from config import (
    EVALUATION, EXPERIMENT_GRID, EXPERIMENT_OUTPUT, EXPERIMENT_VIDEOS,
    EXPERIMENT_WRITE_VIDEO, MODELS, RUN, compatible, resolve_config,
)
from metrics import METRIC_NAMES, evaluate, read_annotations
from pipeline import process_video


SUMMARY_FIELDS = (
    "width", "height", "input_fps", "frame_count", "duration_seconds", "processing_fps",
    "track_id_count", "estimated_identity_count", "selected_count",
)


def configurations(grid, write_video):
    unknown = grid.keys() - RUN.keys()
    if unknown:
        raise ValueError(f"Unknown experiment parameters: {sorted(unknown)}")
    seen = set()
    for values in product(*grid.values()):
        overrides = dict(zip(grid, values))
        if not compatible(RUN | overrides):
            continue
        config = resolve_config(overrides, write_video)
        key = tuple(config.values())
        if key not in seen:
            seen.add(key)
            yield config


def run_experiments():
    configs = list(configurations(EXPERIMENT_GRID, EXPERIMENT_WRITE_VIDEO))
    total = len(configs) * len(EXPERIMENT_VIDEOS)
    print(f"Planned trials: {total}", flush=True)
    if not total:
        raise ValueError("Select at least one video and one compatible configuration")

    videos = []
    missing = set()
    for video, annotation in EXPERIMENT_VIDEOS.items():
        video = Path(video)
        if not video.is_file():
            missing.add(video)
        if annotation is not None and not Path(annotation).is_file():
            missing.add(Path(annotation))
        videos.append((video, annotation))
    for config in configs:
        paths = detector_files(config["detector"])
        if config["reid"] == "integrated":
            paths.append(Path(config["reid_model"]))
        missing.update(path for path in paths if not path.is_file())
    if missing:
        raise FileNotFoundError("Missing experiment files:\n" + "\n".join(map(str, sorted(missing))))

    videos = [(video, annotation, read_annotations(annotation) if annotation is not None else None)
              for video, annotation in videos]
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    directory = Path(EXPERIMENT_OUTPUT)
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "experiments.csv"
    header = (
        "batch", "trial", "video", "annotations", "output", "detector_weights",
        *RUN, *EVALUATION, *SUMMARY_FIELDS, *METRIC_NAMES,
    )
    with csv_path.open("a+", newline="", encoding="utf-8") as file:
        file.seek(0)
        existing = next(csv.reader(file), None)
        if existing and tuple(existing) != header:
            raise ValueError(f"Existing CSV has a different header: {csv_path}")
        writer = csv.DictWriter(file, fieldnames=header)
        if not existing:
            writer.writeheader()
            file.flush()
        for index, (config, (video, annotation, truth)) in enumerate(product(configs, videos), start=1):
            output = directory / batch / f"{index:04d}-{video.stem}.mp4" if EXPERIMENT_WRITE_VIDEO else None
            result = process_video(video, output, config)
            scores = evaluate(result, truth, config, EVALUATION)
            writer.writerow({
                "batch": batch, "trial": index, "video": video, "annotations": annotation,
                "output": output, "detector_weights": MODELS[config["detector"]][1],
                **config, **EVALUATION, **{key: result[key] for key in SUMMARY_FIELDS}, **scores,
            })
            file.flush()
            print(f"[{index}/{total}] {video.name} | {config['detector']} | "
                  f"{config['tracker']} | count {result['selected_count']}", flush=True)
    print(csv_path)


if __name__ == "__main__":
    run_experiments()
