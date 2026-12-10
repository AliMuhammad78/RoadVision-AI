
import argparse

from .config import ROOT, VIDEO_PATH
from .video_processor import process_video
from .report_generator import save_batch_report


def main():

    parser = argparse.ArgumentParser(
        description="RoadVision AI"
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--video",
        type=str,
        help="Video filename"
    )

    group.add_argument(
        "--all",
        action="store_true",
        help="Process all testing videos"
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limit frames for quick testing"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate detection cache"
    )

    args = parser.parse_args()

    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    video_dir = ROOT / "data/videos/testing"

    if args.all:

        videos = sorted(video_dir.glob("*.mp4"))

    elif args.video:

        videos = [video_dir / args.video]

    else:

        videos = [VIDEO_PATH]

    if not videos:
        raise FileNotFoundError("No testing videos found")

    print("=" * 50)
    print("ROADVISION AI")
    print("Developed by Muhammad Ali")
    print("=" * 50)

    reports = []

    for index, video in enumerate(videos, 1):

        print(f"\nVideo {index}/{len(videos)}: {video.name}")

        if not video.exists():
            print(f"Video not found: {video}")
            continue

        report = process_video(
            video,
            max_frames=args.max_frames,
            force=args.force
        )

        reports.append(report)

    # Generate combined batch reports
    if args.all:
        save_batch_report(
            reports,
            max_frames=args.max_frames
        )

    print("\nProcessing completed!")


if __name__ == "__main__":
    main()
