from pathlib import Path
from time import perf_counter

import av

from components.counting import Counter
from components.detection import make_detector
from components.tracking import make_tracker, update_tracker
from components.video import draw_frame, video_writer
from config import resolve_config


def process_video(input_path, output_path, config):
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
    start = perf_counter()
    with av.open(str(input_path)) as source:
        if not source.streams.video:
            raise ValueError(f"No video stream: {input_path}")
        stream = source.streams.video[0]
        fps = stream.average_rate
        if not fps or fps <= 0:
            raise ValueError(f"Missing or invalid frame rate: {input_path}")
        width, height = stream.width, stream.height
        with video_writer(output_path, config["video_codec"], width, height, fps) as write:
            for decoded in source.decode(stream):
                frame = decoded.to_ndarray(format="bgr24")
                if frame.shape[:2] != (height, width):
                    raise ValueError("Frame dimensions changed during decoding")
                detections = detector(frame)
                visible = detections[detections[:, 4] >= config["confidence"]]
                tracks = update_tracker(tracker, visible, frame)
                ids = counter.update(tracks, tracker)
                count = counter.total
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
            if not frames:
                raise ValueError(f"No decoded frames: {input_path}")

    seconds = perf_counter() - start
    return {
        "frames": frames,
        "frame_count": len(frames),
        "width": width,
        "height": height,
        "input_fps": float(fps),
        "duration_seconds": seconds,
        "processing_fps": len(frames) / seconds,
        **counter.summary(),
    }
