from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import av
import cv2


@contextmanager
def video_writer(path, codec, width, height, fps, *, browser_video=False):
    if path is None:
        yield None
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}-{uuid4().hex}.mp4")
    right, bottom = (width % 2, height % 2) if browser_video else (0, 0)
    options = {"movflags": "+faststart"} if browser_video else {}
    try:
        with av.open(str(temporary), mode="w", format="mp4", options=options) as output:
            stream = output.add_stream(codec, rate=fps)
            stream.width = width + right
            stream.height = height + bottom
            stream.pix_fmt = "yuv444p" if stream.width % 2 or stream.height % 2 else "yuv420p"

            def write(frame):
                if right or bottom:
                    frame = cv2.copyMakeBorder(frame, 0, bottom, 0, right, cv2.BORDER_REPLICATE)
                image = av.VideoFrame.from_ndarray(frame, format="bgr24")
                output.mux(stream.encode(image))

            yield write
            output.mux(stream.encode())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def draw_frame(frame, detections, tracks, ids, count, counting):
    labels = {int(row[7]): identity for row, identity in zip(tracks, ids)}
    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = map(int, detection[:4])
        identity = labels.get(index)
        color = (90, 230, 120) if identity is not None else (70, 180, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if identity is not None:
            cv2.putText(frame, f"ID {identity}", (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    label = "Estimated people" if counting == "identities" else "Track IDs"
    text = f"Detected: {len(detections)}  |  {label}: {count}"
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(frame, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    color, thickness, cv2.LINE_AA)
