from pathlib import Path
from time import perf_counter

import av

from components.counting import Counter
from components.detection import make_detector
from components.tracking import make_tracker, update_tracker
from components.video import draw_frame, video_writer
from config import resolve_config


class InvalidVideoError(ValueError):
    pass


def process_video(input_path, output_path, config, *, collect_frames=True,
                  browser_video=False, on_progress=None):
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing input video: {input_path}")
    if output_path is not None and Path(output_path).resolve() == input_path.resolve():
        raise ValueError("Output must be different from input")

    config = resolve_config(config, write_video=output_path is not None)
    detector = make_detector(config)
    tracker = make_tracker(config)
    counter = Counter(config)
    frames = []
    frame_count = 0
    start = perf_counter()
    with av.open(str(input_path)) as source:
        if not source.streams.video:
            raise InvalidVideoError(f"No video stream: {input_path}")
        stream = source.streams.video[0]
        fps = stream.average_rate
        if not fps or fps <= 0:
            raise InvalidVideoError(f"Missing or invalid frame rate: {input_path}")
        width, height = stream.width, stream.height
        with video_writer(output_path, config["video_codec"], width, height, fps,
                          browser_video=browser_video) as write:
            if on_progress is not None:
                total_frames = stream.frames or None
                on_progress("analyzing", 0, total_frames)
                next_update = perf_counter()
            for decoded in source.decode(stream):
                frame = decoded.to_ndarray(format="bgr24")
                if frame.shape[:2] != (height, width):
                    raise InvalidVideoError("Frame dimensions changed during decoding")
                detections = detector(frame)
                visible = detections[detections[:, 4] >= config["confidence"]]
                tracks = update_tracker(tracker, visible, frame)
                ids = counter.update(tracks, tracker)
                count = counter.total
                frame_count += 1
                if collect_frames:
                    frames.append({
                        "detections": detections,
                        "tracks": tracks[:, :6],
                        "identity_ids": ids,
                        "visible_count": len(visible),
                        "selected_count": count,
                    })
                if write:
                    draw_frame(frame, visible, tracks, ids, count, config["counting"])
                    write(frame)
                if on_progress is not None and (now := perf_counter()) >= next_update:
                    on_progress("analyzing", frame_count, total_frames)
                    next_update = now + 0.25
            if not frame_count:
                raise InvalidVideoError(f"No decoded frames: {input_path}")
            if on_progress is not None:
                on_progress("finalizing", frame_count, total_frames)

    seconds = perf_counter() - start
    return {
        "frames": frames,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "input_fps": float(fps),
        "duration_seconds": seconds,
        "processing_fps": frame_count / seconds,
        **counter.summary(),
    }
