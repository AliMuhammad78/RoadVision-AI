
import cv2

from .config import ROOT
from .cache_manager import get_or_create_cache
from .visualizer import RoadVisualizer
from .video_encoder import convert_to_h264

from .report_generator import (
    prepare_report,
    save_screenshots,
    save_report
)


def process_video(
    video_path,
    max_frames=None,
    force=False,
    progress_callback=None
):

    # ================= DETECTION CACHE =================

    data = get_or_create_cache(
        video_path,
        max_frames=max_frames,
        force=force,
        progress_callback=progress_callback
    )

    report, screenshot_schedule = prepare_report(data)

    # ================= VIDEO INITIALIZATION =================

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Unable to open video")

    visualizer = RoadVisualizer(
        data["width"],
        data["height"]
    )

    # ================= OUTPUT DIRECTORIES =================

    output_dir = ROOT / "outputs/videos/visualized"
    screenshot_dir = ROOT / "outputs/screenshots"

    if max_frames:

        output_dir /= f"preview_{max_frames}"
        screenshot_dir /= f"preview_{max_frames}"

    screenshot_dir /= video_path.stem

    output_dir.mkdir(parents=True, exist_ok=True)
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{video_path.stem}.mp4"

    # ================= VIDEO WRITER =================

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        data["video_fps"],
        visualizer.output_size
    )

    if not writer.isOpened():

        cap.release()
        writer.release()

        raise RuntimeError("Unable to create output video")

    print("Rendering video from cached detections...")

    # ================= VIDEO RENDERING =================

    try:

        if progress_callback:

            progress_callback(
                "rendering",
                0,
                data["total_frames"]
            )

        for frame_data in data["frames"]:

            ret, frame = cap.read()

            if not ret:
                raise RuntimeError(
                    "Video ended before cached frames"
                )

            # Save original pothole evidence
            save_screenshots(
                frame,
                frame_data["frame_number"],
                screenshot_schedule,
                screenshot_dir
            )

            # Render professional interface
            rendered = visualizer.render(
                frame=frame,
                detections=frame_data["detections"],
                total=frame_data["total_potholes"],
                fps=frame_data["processing_fps"],
                frame_number=frame_data["frame_number"],
                total_frames=data["total_frames"]
            )

            writer.write(rendered)

            # Send rendering progress to backend
            if progress_callback:

                progress_callback(
                    "rendering",
                    frame_data["frame_number"],
                    data["total_frames"]
                )

            # Terminal progress
            if frame_data["frame_number"] % 50 == 0:

                print(
                    f'Rendering {frame_data["frame_number"]}'
                    f'/{data["total_frames"]}'
                )

    finally:

        cap.release()
        writer.release()

    # ================= H.264 ENCODING =================

    if progress_callback:

        progress_callback(
            "encoding",
            0,
            0
        )

    convert_to_h264(output_path)

    # ================= REPORT GENERATION =================

    if progress_callback:

        progress_callback(
            "reporting",
            0,
            0
        )

    save_report(
        report,
        video_path,
        max_frames=max_frames
    )

    # ================= FINAL RESULTS =================

    print("\nRoadVision AI processing completed!")

    print(f"Video saved: {output_path}")

    print(
        f'Total pothole tracks: '
        f'{data["total_potholes"]}'
    )

    print(
        f'Screenshots saved: '
        f'{report["summary"]["screenshots_saved"]}'
    )

    return report
