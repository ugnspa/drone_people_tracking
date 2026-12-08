import numpy as np
from scipy.spatial.distance import cdist
from ultralytics.trackers.utils.matching import linear_assignment


class Counter:
    def __init__(self, config):
        self.use_identities = config["counting"] == "identities"
        self.buffer = config["track_buffer"]
        self.max_gap = config["identity_max_gap"]
        self.similarity = config["identity_similarity"]
        # An identity (or a track in track_ids mode) is counted only after it was seen on this many frames.
        # 1 = count everything (the old behaviour). Short flickers and fragments are dropped from the count;
        # the IDs drawn on the video and used for IDF1 are not changed.
        self.min_frames = config.get("min_track_frames", 1) or 1
        self.aliases = {}
        self.gallery = {}
        self.seen = {}
        self.total = 0

    def update(self, tracks, tracker):
        track_ids = [int(value) for value in tracks[:, 4]]
        new_ids = [key for key in track_ids if key not in self.aliases]
        if self.use_identities:
            active = {track.track_id: track for track in tracker.tracked_stracks}
            new_tracks = [active[key] for key in new_ids if active[key].smooth_feat is not None]
            if new_tracks:
                unavailable = {
                    self.aliases[track.track_id]
                    for track in (*active.values(), *tracker.lost_stracks)
                    if track.track_id in self.aliases
                }
                self.link_expired(new_tracks, tracker.frame_id, unavailable)
        for key in new_ids:
            if key not in self.aliases:
                self.aliases[key] = key
                self.total += 1
        ids = [self.aliases[key] for key in track_ids]
        for identity in set(ids):
            self.seen[identity] = self.seen.get(identity, 0) + 1
        if self.use_identities:
            for key, identity in zip(track_ids, ids):
                track = active[key]
                if track.smooth_feat is not None:
                    self.gallery[identity] = (track.frame_id, track.smooth_feat)
        return ids

    def link_expired(self, tracks, frame_number, unavailable):
        candidates = [
            (key, last, feature) for key, (last, feature) in self.gallery.items()
            if key not in unavailable and self.buffer < frame_number - last <= self.max_gap + 1
        ]
        if not candidates:
            return

        costs = cdist(
            [track.smooth_feat for track in tracks],
            [feature for _, _, feature in candidates], metric="cosine",
        )
        gaps = np.array([track.start_frame for track in tracks])[:, None] - [
            last for _, last, _ in candidates
        ]
        costs[(gaps <= self.buffer) | (gaps > self.max_gap)] = np.inf
        links, _, _ = linear_assignment(costs, 1 - self.similarity)
        for row, col in links:
            self.aliases[tracks[row].track_id] = candidates[col][0]

    def summary(self):
        track_count = len(self.aliases)  # all track IDs, before the length filter
        counted = sum(1 for frames in self.seen.values() if frames >= self.min_frames)
        identity_count = counted if self.use_identities else None
        return {
            "track_id_count": track_count,
            "estimated_identity_count": identity_count,
            "selected_count": counted,
        }