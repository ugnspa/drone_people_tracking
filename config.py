from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {
    "rtdetr_l": ("rtdetr", ROOT / "models/rtdetr_l_hituav.pt"),
    "yolo12l": ("yolo", ROOT / "models/yolo12l_hituav.pt"),
    "uav_yolov8s": ("yolo", ROOT / "models/uav-yolo8s.pt"),
}
GMC_METHODS = {"none": "none", "sparse": "sparseOptFlow", "ecc": "ecc"}

INPUT = ROOT / "data/videos/T2.MP4"
OUTPUT = ROOT / "results/T2_Result.mp4"

RUN = {
    "detector": "rtdetr_l",
    "tracker": "botsort",
    "gmc": "sparse",
    "reid": "integrated",
    "counting": "identities",
    "device": "cuda:0",  # set "cpu" for CPU-only PyTorch
    "imgsz": 640,
    "inference_conf": 0.01,
    "confidence": 0.75,
    "nms_iou": 0.70,
    "max_detections": 300,
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.10,
    "new_track_thresh": 0.25,
    "match_thresh": 0.80,
    "track_buffer": 30,
    "fuse_score": True,
    "reid_model": ROOT / "models/yolo26n-reid.onnx",
    "reid_device": "cpu",
    "proximity_thresh": 0.50,
    "appearance_thresh": 0.80,
    "identity_similarity": 0.90,
    "identity_max_gap": 300,
    "video_codec": "libx264",
}

EXPERIMENT_VIDEOS = {
    INPUT: None,
    ROOT / "data/videos/T2.MP4": None,
    ROOT / "data/videos/T3.MP4": None,
}
EXPERIMENT_OUTPUT = ROOT / "results"
EXPERIMENT_WRITE_VIDEO = False
EXPERIMENT_GRID = {
    "detector": list(MODELS),
    "tracker": ["botsort", "bytetrack"],
    "gmc": list(GMC_METHODS),
    "reid": ["none", "integrated"],
    "counting": ["track_ids", "identities"],
}
EVALUATION = {"mot_iou": 0.50, "recovery_gap": 5}

OPTIONS = {
    "detector": MODELS,
    "tracker": ("botsort", "bytetrack"),
    "gmc": GMC_METHODS,
    "reid": ("none", "integrated"),
    "counting": ("track_ids", "identities"),
}
REID_FIELDS = ("reid_model", "reid_device", "proximity_thresh", "appearance_thresh")
IDENTITY_FIELDS = ("identity_similarity", "identity_max_gap")
TRACKER_FIELDS = (
    "track_high_thresh", "track_low_thresh", "new_track_thresh",
    "match_thresh", "track_buffer", "fuse_score",
)


def compatible(config):
    for key, options in OPTIONS.items():
        if config[key] not in options:
            raise ValueError(f"Unknown {key}: {config[key]}")
    if config["tracker"] == "bytetrack" and (config["gmc"], config["reid"]) != ("none", "none"):
        return False
    return config["counting"] != "identities" or config["reid"] == "integrated"


def resolve_config(overrides, write_video):
    unknown = overrides.keys() - RUN.keys()
    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")
    config = RUN | overrides
    if not compatible(config):
        raise ValueError("ByteTrack requires gmc=reid=none. Identity counting requires integrated Re-ID.")
    inactive = []
    if MODELS[config["detector"]][0] != "yolo":
        inactive.append("nms_iou")
    if config["reid"] == "none":
        inactive.extend(REID_FIELDS)
    if config["counting"] == "track_ids":
        inactive.extend(IDENTITY_FIELDS)
    if not write_video:
        inactive.append("video_codec")
    config.update(dict.fromkeys(inactive))

    thresholds = (
        "inference_conf", "confidence", "nms_iou", "track_low_thresh", "track_high_thresh",
        "new_track_thresh", "match_thresh", "proximity_thresh", "appearance_thresh",
        "identity_similarity",
    )
    for key in thresholds:
        value = config[key]
        if key not in inactive and (value is None or not 0 <= value <= 1):
            raise ValueError(f"{key} must be in [0, 1]")
    if config["reid"] == "integrated" and not config["reid_model"]:
        raise ValueError("Integrated Re-ID requires a local encoder file")
    if config["inference_conf"] > config["confidence"]:
        raise ValueError("inference_conf must be <= confidence")
    if config["track_low_thresh"] >= config["track_high_thresh"]:
        raise ValueError("track_low_thresh must be < track_high_thresh")

    minimums = {"imgsz": 32, "max_detections": 10, "track_buffer": 1, "identity_max_gap": 1}
    for key, minimum in minimums.items():
        if key in inactive:
            continue
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if config["imgsz"] % 32:
        raise ValueError("imgsz must be a multiple of 32")
    if config["counting"] == "identities" and config["identity_max_gap"] <= config["track_buffer"]:
        raise ValueError("identity_max_gap must exceed track_buffer")
    return config
