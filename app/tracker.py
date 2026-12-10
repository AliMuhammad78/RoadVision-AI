
import numpy as np

from collections import defaultdict

from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.engine.results import Boxes
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml


# ================= TRACKING SETTINGS =================

MIN_TRACK_HITS = 3

TRACK_HIGH_THRESHOLD = 0.30
TRACK_LOW_THRESHOLD = 0.10
NEW_TRACK_THRESHOLD = 0.30

TRACK_BUFFER = 45
MATCH_THRESHOLD = 0.85


class PotholeTracker:

    def __init__(self):

        config = YAML.load(
            check_yaml("botsort.yaml")
        )

        config.update({

            "track_high_thresh": TRACK_HIGH_THRESHOLD,

            "track_low_thresh": TRACK_LOW_THRESHOLD,

            "new_track_thresh": NEW_TRACK_THRESHOLD,

            "track_buffer": TRACK_BUFFER,

            "match_thresh": MATCH_THRESHOLD,

            "fuse_score": False,

            "gmc_method": "sparseOptFlow",

            "with_reid": False
        })

        args = IterableSimpleNamespace(**config)

        self.tracker = BOTSORT(args)

        # Tracking statistics
        self.track_hits = defaultdict(int)

        self.unique_ids = set()

        self.frame_number = 0

        self.last_seen = {}

    # ================= UPDATE TRACKS =================

    def update(self, detections, frame):

        self.frame_number += 1

        rows = []

        for detection in detections:

            rows.append([
                *detection["bbox"],
                detection["confidence"],
                0
            ])

        data = np.asarray(
            rows,
            dtype=np.float32
        ).reshape(-1, 6)

        boxes = Boxes(
            data,
            frame.shape[:2]
        )

        # Update tracker even when no detections exist
        tracks = self.tracker.update(
            boxes,
            frame
        )

        # Preserve all valid detector outputs
        results = [
            {
                **detection,
                "track_id": None
            }
            for detection in detections
        ]

        if tracks is None or len(tracks) == 0:
            return results

        assigned_ids = set()
        assigned_detections = set()

        # ================= PROCESS TRACKS =================

        for track in tracks:

            if len(track) != 8:
                continue

            if not np.isfinite(track).all():
                continue

            track_id = int(track[4])

            detection_index = int(track[7])

            # Validate track ID
            if track_id <= 0:
                continue

            # Validate detection index
            if not 0 <= detection_index < len(results):
                continue

            # Prevent duplicate assignments
            if track_id in assigned_ids:
                continue

            if detection_index in assigned_detections:
                continue

            assigned_ids.add(track_id)

            assigned_detections.add(detection_index)

            # Count each track only once per frame
            if self.last_seen.get(track_id) != self.frame_number:

                self.track_hits[track_id] += 1

                self.last_seen[track_id] = self.frame_number

            # Confirm persistent pothole tracks
            if self.track_hits[track_id] >= MIN_TRACK_HITS:

                self.unique_ids.add(track_id)

            # Assign tracking ID to original detection
            results[detection_index]["track_id"] = track_id

        return results

    # ================= TRACKING STATISTICS =================

    @property
    def total_potholes(self):

        return len(self.unique_ids)

    @property
    def total_created_tracks(self):

        return len(self.track_hits)

    @property
    def tentative_tracks(self):

        return len(
            set(self.track_hits.keys()) - self.unique_ids
        )

    def get_statistics(self):

        return {
            "frames_processed": self.frame_number,

            "observed_tracks": self.total_created_tracks,

            "confirmed_tracks": self.total_potholes,

            "tentative_tracks": self.tentative_tracks
        }
