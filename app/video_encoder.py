import subprocess
import shutil

from pathlib import Path


def convert_to_h264(video_path):

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg is not installed")

    temp_path = video_path.with_name(
        f"{video_path.stem}_web.mp4"
    )

    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(video_path),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(temp_path)
    ]

    print("Converting video to H.264...")

    try:

        subprocess.run(command, check=True)

        temp_path.replace(video_path)

    except Exception:

        temp_path.unlink(missing_ok=True)
        raise

    print("Browser-compatible video generated!")

    return video_path