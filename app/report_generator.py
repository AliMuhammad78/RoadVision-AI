import cv2
import csv
import json

from collections import defaultdict
from statistics import mean

from .config import ROOT


def prepare_report(data):

    tracks = defaultdict(list)
    confidences = []

    for frame in data["frames"]:

        frame_tracks = {}

        for detection in frame["detections"]:

            confidence = detection["confidence"]
            confidences.append(confidence)

            track_id = detection.get("track_id")

            if track_id is None:
                continue

            entry = {
                "frame": frame["frame_number"],
                "timestamp": frame["timestamp"],
                "confidence": confidence,
                "bbox": detection["bbox"]
            }

            previous = frame_tracks.get(track_id)

            if previous is None or confidence > previous["confidence"]:
                frame_tracks[track_id] = entry

        for track_id, entry in frame_tracks.items():
            tracks[track_id].append(entry)

    potholes = []
    screenshot_schedule = defaultdict(list)

    for track_id, observations in sorted(tracks.items()):

        # Ignore tracks observed in fewer than 3 frames
        if len(observations) < 3:
            continue

        best = max(
            observations,
            key=lambda item: item["confidence"]
        )

        record = {
            "track_id": track_id,
            "first_seen_seconds": round(
                observations[0]["timestamp"], 2
            ),
            "last_seen_seconds": round(
                observations[-1]["timestamp"], 2
            ),
            "frames_detected": len(observations),
            "best_frame": best["frame"],
            "best_confidence": round(best["confidence"], 4),
            "average_confidence": round(
                mean(x["confidence"] for x in observations), 4
            ),
            "screenshot": ""
        }

        potholes.append(record)

        screenshot_schedule[best["frame"]].append({
            "bbox": best["bbox"],
            "record": record
        })

    visible_counts = [
        frame["visible_potholes"]
        for frame in data["frames"]
    ]

    summary = {
        "video_name": data["video_name"],
        "width": data["width"],
        "height": data["height"],
        "video_fps": round(data["video_fps"], 2),
        "total_frames": data["total_frames"],
        "duration_seconds": round(
            data["total_frames"] / data["video_fps"], 2
        ),
        "estimated_unique_potholes": data["total_potholes"],
        "reported_tracks": len(potholes),
        "total_detections": len(confidences),
        "maximum_visible_potholes": max(
            visible_counts, default=0
        ),
        "average_visible_potholes": round(
            mean(visible_counts), 2
        ) if visible_counts else 0,
        "average_confidence": round(
            mean(confidences), 4
        ) if confidences else 0,
        "processing_time_seconds": round(
            data["processing_time"], 2
        ),
        "average_processing_fps": round(
            data["total_frames"]
            / max(data["processing_time"], 1e-6), 2
        )
    }

    report = {
        "project": "RoadVision AI",
        "developer": "Muhammad Ali",
        "summary": summary,
        "potholes": potholes
    }

    return report, screenshot_schedule


def save_screenshots(frame, frame_number,
                     schedule, screenshot_dir):

    height, width = frame.shape[:2]

    for item in schedule.get(frame_number, []):

        x1, y1, x2, y2 = map(int, item["bbox"])

        # Include surrounding road context
        padding = max(
            5, int(max(x2 - x1, y2 - y1) * 0.15)
        )

        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(width, x2 + padding)
        y2 = min(height, y2 + padding)

        if x2 <= x1 or y2 <= y1:
            continue

        crop = frame[y1:y2, x1:x2]

        record = item["record"]

        filename = (
            f'pothole_{record["track_id"]:03d}.jpg'
        )

        path = screenshot_dir / filename

        if cv2.imwrite(str(path), crop):
            record["screenshot"] = (
                path.relative_to(ROOT).as_posix()
            )


def write_csv(path, rows, fieldnames):

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def save_report(report, video_path, max_frames=None):

    report_dir = ROOT / "outputs/reports"

    if max_frames:
        report_dir /= f"preview_{max_frames}"

    report_dir.mkdir(parents=True, exist_ok=True)

    json_path = report_dir / f"{video_path.stem}.json"
    csv_path = report_dir / f"{video_path.stem}.csv"

    report["summary"]["screenshots_saved"] = sum(
        bool(item["screenshot"])
        for item in report["potholes"]
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    fields = [
        "track_id",
        "first_seen_seconds",
        "last_seen_seconds",
        "frames_detected",
        "best_frame",
        "best_confidence",
        "average_confidence",
        "screenshot"
    ]

    write_csv(csv_path, report["potholes"], fields)

    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")

    return report


def save_batch_report(reports, max_frames=None):

    if not reports:
        return

    report_dir = ROOT / "outputs/reports"

    if max_frames:
        report_dir /= f"preview_{max_frames}"

    report_dir.mkdir(parents=True, exist_ok=True)

    summaries = [
        report["summary"]
        for report in reports
    ]

    batch = {
        "project": "RoadVision AI",
        "developer": "Muhammad Ali",
        "videos_processed": len(summaries),
        "sum_of_estimated_pothole_tracks": sum(
            s["estimated_unique_potholes"]
            for s in summaries
        ),
        "total_frames_processed": sum(
            s["total_frames"] for s in summaries
        ),
        "total_processing_time_seconds": round(
            sum(
                s["processing_time_seconds"]
                for s in summaries
            ), 2
        ),
        "videos": summaries
    }

    with open(
        report_dir / "batch_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(batch, file, indent=4)

    write_csv(
        report_dir / "batch_summary.csv",
        summaries,
        list(summaries[0].keys())
    )

    print("Batch reports generated successfully!")