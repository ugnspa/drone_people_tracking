"""Parameter sweeps over config.RUN with evaluation against annotations.

EXPERIMENT_GRID in config.py can be
  * one grid (dict): every combination of the listed values is tested, or
  * a list of grids (staged sweep): each grid is expanded on its own and the results are joined.
  * [{}] runs RUN exactly once per video (reproduces the final configuration).
Parameters a grid does not list are taken from RUN. Incompatible combinations (ByteTrack with GMC/Re-ID,
identity counting without Re-ID) and invalid ones (e.g. identity_max_gap <= track_buffer) are skipped,
and trials that differ only in inactive parameters are run once.

Results are appended to results/experiments_annotations.csv (";" separated, opens as a table in Lithuanian Excel).
Resume: trials already in that file (same video, annotations and settings) are skipped, so an interrupted
sweep (Ctrl+C) continues where it stopped. Set RESUME = False to run everything again.
Close the CSV in Excel while experiments run (Windows locks open files).
"""
import csv
import time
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

RESUME = True

# Lithuanian (and most European) Excel expects ";" between columns. Set DECIMAL = "," if numbers open as text.
DELIMITER = ";"
DECIMAL = "."

CSV_FILE_NAME = "experiments_annotations.csv"
SUMMARY_FIELDS = (
    "width", "height", "input_fps", "frame_count", "duration_seconds", "processing_fps",
    "track_id_count", "estimated_identity_count", "selected_count",
)


def configurations(grids, write_video):
    """Yield unique, valid configurations from one grid or a list of grids, with the stage number."""
    grids = grids if isinstance(grids, list) else [grids]
    seen = set()
    for stage, grid in enumerate(grids, start=1):
        unknown = grid.keys() - RUN.keys()
        if unknown:
            raise ValueError(f"Unknown experiment parameters in grid {stage}: {sorted(unknown)}")
        added = incompatible = invalid = 0
        for values in product(*grid.values()):
            overrides = dict(zip(grid, values))
            if not compatible(RUN | overrides):
                incompatible += 1
                continue
            try:
                config = resolve_config(overrides, write_video)
            except ValueError:
                invalid += 1
                continue
            key = tuple(config.values())
            if key not in seen:
                seen.add(key)
                added += 1
                yield stage, config
        print(f"Grid {stage}: {added} new configurations "
              f"(skipped {incompatible} incompatible, {invalid} invalid, rest duplicates)", flush=True)


def as_cell(value):
    """The text written to the CSV for a value; also used to recognise trials already in the CSV."""
    if value is None:
        return ""
    if isinstance(value, float):
        return str(value).replace(".", DECIMAL)
    return str(value)


def done_trials(csv_path, header):
    if not RESUME or not csv_path.is_file():
        return set()
    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter=DELIMITER)
        if tuple(reader.fieldnames or ()) != header:
            return set()
        return {(row["video"], row["annotations"], *(row[key] for key in RUN)) for row in reader}


def run_experiments():
    configs = list(configurations(EXPERIMENT_GRID, EXPERIMENT_WRITE_VIDEO))
    if not configs or not EXPERIMENT_VIDEOS:
        raise ValueError("Select at least one video and one compatible configuration")

    videos, missing = [], set()
    for video, annotation in EXPERIMENT_VIDEOS.items():
        video = Path(video)
        if not video.is_file():
            missing.add(video)
        if annotation is not None and not Path(annotation).is_file():
            missing.add(Path(annotation))
        videos.append((video, annotation))
    for _, config in configs:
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
    csv_path = directory / CSV_FILE_NAME
    header = (
        "batch", "trial", "stage", "video", "annotations", "output", "detector_weights",
        *RUN, *EVALUATION, *SUMMARY_FIELDS, *METRIC_NAMES,
    )

    done = done_trials(csv_path, header)
    plan = [(stage, config, video, annotation, truth)
            for stage, config in configs for video, annotation, truth in videos
            if (str(video), as_cell(annotation), *(as_cell(config[key]) for key in RUN)) not in done]
    total = len(plan)
    print(f"Planned trials: {len(configs) * len(videos)}  |  already done: {len(configs) * len(videos) - total}"
          f"  |  to run now: {total}", flush=True)
    if not total:
        print(csv_path)
        return

    with csv_path.open("a+", newline="", encoding="utf-8") as file:
        file.seek(0)
        existing = next(csv.reader(file, delimiter=DELIMITER), None)
        if existing and tuple(existing) != header:
            raise ValueError(f"Existing CSV has a different header: {csv_path}\n"
                             f"Rename or move it, then run again.")
        writer = csv.DictWriter(file, fieldnames=header, delimiter=DELIMITER)
        if not existing:
            writer.writeheader()
            file.flush()
        started = time.perf_counter()
        for index, (stage, config, video, annotation, truth) in enumerate(plan, start=1):
            output = directory / batch / f"{index:04d}-{video.stem}.mp4" if EXPERIMENT_WRITE_VIDEO else None
            result = process_video(video, output, config)
            scores = evaluate(result, truth, config, EVALUATION)
            row = {
                "batch": batch, "trial": index, "stage": stage, "video": video, "annotations": annotation,
                "output": output, "detector_weights": MODELS[config["detector"]][1],
                **config, **EVALUATION, **{key: result[key] for key in SUMMARY_FIELDS}, **scores,
            }
            writer.writerow({key: as_cell(value) for key, value in row.items()})
            file.flush()
            per_trial = (time.perf_counter() - started) / index
            left = per_trial * (total - index)
            error = scores.get("percent_count_error")
            print(f"[{index}/{total}] grid {stage} | {video.name} | {config['detector']} | {config['tracker']} "
                  f"| gmc {config['gmc']} | reid {config['reid']} | {config['counting']} "
                  f"| count {result['selected_count']}"
                  + (f" | error {error:.1f}%" if error is not None else "")
                  + f" | left ~{left / 60:.0f} min", flush=True)
    print(csv_path)


if __name__ == "__main__":
    run_experiments()