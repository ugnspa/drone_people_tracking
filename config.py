from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {
    "rtdetr_l": ("rtdetr", ROOT / "models/rtdetr_l_hituav.pt"),
    "yolo12l": ("yolo", ROOT / "models/yolo12l_hituav.pt"),
    "uav_yolov8s": ("yolo", ROOT / "models/uav-yolo8s.pt"),
    # YOLO12-L fine-tuned 10 epochs on HIT-UAV (person only) + 184 background frames from T1 (best.pt)
    "yolo12l_bg": ("yolo", ROOT / "models/yolo12l_bg.pt"),
}
GMC_METHODS = {"none": "none", "sparse": "sparseOptFlow", "ecc": "ecc"}

# Single run with main.py: processes INPUT with RUN and writes the result video to OUTPUT
INPUT = ROOT / "data/videos/T3.MP4"
OUTPUT = ROOT / "results/T3_Result.mp4"

# Final configuration (see eksperimentu_ataskaita.docx).
# T2 / T3: IDF1 0.456 / 0.429, counted 49 / 61 (true 40 / 132), ~10 frames/s on RTX 3050 Laptop.
RUN = {
    "detector": "yolo12l_bg",
    "tracker": "botsort",
    "gmc": "sparse",
    "reid": "integrated",
    "counting": "identities",
    "device": "cuda:0",  # set "cpu" for CPU-only PyTorch
    "imgsz": 640,  # the model was trained at 640; 960/1280 made results much worse
    "inference_conf": 0.01,
    "confidence": 0.25,  # retrained model scores lower: 0.25 keeps recall ~0.5 (0.55 drops it to 0.17)
    "nms_iou": 0.70,
    "max_detections": 300,
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.10,
    "new_track_thresh": 0.45,  # a NEW track starts only from a confident detection (fewer flicker tracks)
    "match_thresh": 0.80,
    "track_buffer": 150,  # 5 s at 30 fps
    "fuse_score": True,
    "reid_model": ROOT / "models/yolo26n-reid.onnx",
    "reid_device": "cpu",  # uses the ONNX Runtime build in requirements.txt
    "proximity_thresh": 0.50,
    "appearance_thresh": 0.80,
    "identity_similarity": 0.90,  # lower values merge different people (IDF1 drops)
    "identity_max_gap": 900,  # 30 s at 30 fps: people returning on the next pass
    "min_track_frames": 30,  # a person is counted after 1 s of tracking (removes short false tracks)
    "video_codec": "libx264",
}

# T1 frames were used to train yolo12l_bg, so T1 is not used for evaluation any more.
EXPERIMENT_VIDEOS = {
    "data/videos/T2.MP4": "data/annotations/T2.csv",
    "data/videos/T3.MP4": "data/annotations/T3.csv",
}
EXPERIMENT_OUTPUT = ROOT / "results"
EXPERIMENT_WRITE_VIDEO = False

# One empty grid = run RUN exactly once per video (reproduces the final numbers).
# For a new sweep list only what changes, e.g. [{"min_track_frames": [15, 30, 60]}].
EXPERIMENT_GRID = [{}]
EVALUATION = {"mot_iou": 0.50, "recovery_gap": 60}  # 2 s at 30 fps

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

    minimums = {"imgsz": 32, "max_detections": 10, "track_buffer": 1, "identity_max_gap": 1, "min_track_frames": 1}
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
