
import cv2
import json
import time
import math
import hashlib

from pathlib import Path

from . import config
from .detector import PotholeDetector
from .tracker import PotholeTracker


# ================= FILE SIGNATURE =================

def file_signature(path):

    path = Path(path)

    stat = path.stat()

    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "modified": stat.st_mtime_ns
    }


# ================= CACHE SIGNATURE =================

def get_signature(video_path, max_frames):

    road_roi = config.get_road_roi(video_path)

    # Normalize ROI coordinates for JSON compatibility
    if road_roi is not None:

        road_roi = [
            [float(x), float(y)]
            for x, y in road_roi
        ]

    return {
        "video": file_signature(video_path),
        "model": file_signature(config.MODEL_PATH),

        "mode": config.DETECTION_MODE,
        "device": config.DEVICE,
        "confidence": config.CONFIDENCE,
        "image_size": config.IMAGE_SIZE,

        "slice_height": config.SLICE_HEIGHT,
        "slice_width": config.SLICE_WIDTH,
        "overlap": config.OVERLAP_RATIO,

        "road_roi": road_roi,

        "max_frames": max_frames,

        "pipeline": hashlib.sha256(
            (config.ROOT / "app/detector.py").read_bytes()
            + (config.ROOT / "app/tracker.py").read_bytes()
        ).hexdigest()
    }


# ================= CACHE MANAGER =================

def get_or_create_cache(
    video_path,
    max_frames=None,
    force=False,
    progress_callback=None
):

    video_path = Path(video_path)

    cache_dir = config.CACHE_DIR

    if max_frames:

        cache_dir /= f"preview_{max_frames}"

    cache_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cache_path = cache_dir / f"{video_path.stem}.json"

    signature = get_signature(
        video_path,
        max_frames
    )

    road_roi = signature["road_roi"]

    # ================= CACHE REUSE =================

    if cache_path.exists() and not force:

        try:

            with open(
                cache_path,
                "r",
                encoding="utf-8"
            ) as file:

                cached = json.load(file)

            if (
                isinstance(cached, dict)
                and cached.get("signature") == signature
                and cached.get("frames")
            ):

                print(f"Using cached results: {cache_path}")

                if progress_callback:

                    progress_callback(
                        "cached",
                        cached["total_frames"],
                        cached["total_frames"]
                    )

                return cached

            print(
                "Cache configuration changed. "
                "Regenerating AI results."
            )

        except (json.JSONDecodeError, OSError):

            print(
                "Unable to read existing cache. "
                "Generating new cache."
            )

    # ================= INITIALIZATION =================

    print(f"Generating AI cache for {video_path.name}")

    print(f"Detection mode: {config.DETECTION_MODE}")

    print(
        f"Road ROI: "
        f"{'Enabled' if road_roi is not None else 'Full frame'}"
    )

    detector = PotholeDetector(
        mode=config.DETECTION_MODE,
        road_roi=road_roi
    )

    tracker = PotholeTracker()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        cap.release()

        raise RuntimeError("Unable to open video")

    # ================= VIDEO INFORMATION =================

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not math.isfinite(fps) or fps <= 0:

        fps = 30.0

    frame_count = cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )

    expected_frames = (
        int(frame_count)
        if math.isfinite(frame_count) and frame_count > 0
        else 0
    )

    if max_frames:

        expected_frames = (
            min(expected_frames, max_frames)
            if expected_frames > 0
            else max_frames
        )

    data = {
        "signature": signature,
        "video_name": video_path.name,

        "width": int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        ),

        "height": int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        ),

        "video_fps": fps,

        "detection_mode": config.DETECTION_MODE,

        "roi_enabled": road_roi is not None,

        "road_roi": road_roi,

        "frames": []
    }

    start_time = time.perf_counter()

    frame_number = 0

    # ================= DETECTION AND TRACKING =================

    try:

        if progress_callback:

            progress_callback(
                "detection",
                0,
                expected_frames
            )

        while True:

            if max_frames and frame_number >= max_frames:

                break

            ret, frame = cap.read()

            if not ret:

                break

            frame_number += 1

            # AI detection with confidence,
            # ROI and duplicate filtering
            detections = detector.detect(frame)

            # Object tracking
            tracked = tracker.update(
                detections,
                frame
            )

            elapsed = (
                time.perf_counter() - start_time
            )

            # Save frame-level results
            data["frames"].append({
                "frame_number": frame_number,

                "timestamp": (
                    frame_number - 1
                ) / fps,

                "visible_potholes": len(tracked),

                "total_potholes": (
                    tracker.total_potholes
                ),

                "processing_fps": (
                    frame_number / max(elapsed, 1e-6)
                ),

                "detections": [
                    {
                        "bbox": list(
                            map(float, d["bbox"])
                        ),

                        "confidence": float(
                            d["confidence"]
                        ),

                        "class": str(d["class"]),

                        "track_id": (
                            int(d["track_id"])
                            if d.get("track_id") is not None
                            else None
                        )
                    }
                    for d in tracked
                ]
            })

            # ================= BACKEND PROGRESS =================

            if progress_callback:

                progress_callback(
                    "detection",
                    frame_number,
                    expected_frames
                )

            # ================= TERMINAL PROGRESS =================

            if frame_number % 10 == 0:

                print(
                    f"Frame {frame_number}/"
                    f"{expected_frames or '?'} | "
                    f"Visible: {len(tracked)} | "
                    f"Total: {tracker.total_potholes}"
                )

    finally:

        cap.release()

    # ================= FINAL STATISTICS =================

    if not data["frames"]:

        raise RuntimeError("No frames processed")

    data["total_frames"] = frame_number

    data["total_potholes"] = tracker.total_potholes

    data["processing_time"] = (
        time.perf_counter() - start_time
    )

    # ================= SAVE CACHE =================

    temp_path = cache_path.with_suffix(".tmp")

    try:

        with open(
            temp_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                separators=(",", ":")
            )

        temp_path.replace(cache_path)

    except Exception:

        temp_path.unlink(missing_ok=True)

        raise

    # ================= COMPLETION =================

    print(f"Cache saved: {cache_path}")

    if progress_callback:

        progress_callback(
            "detection",
            frame_number,
            frame_number
        )

    return data
