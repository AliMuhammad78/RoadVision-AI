
import json
import re

from uuid import uuid4
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ROOT


# ================= DIRECTORIES =================

TESTING_DIR = ROOT / "data/videos/testing"
UPLOAD_DIR = ROOT / "data/videos/uploads"

VIDEO_DIR = ROOT / "outputs/videos/visualized"
SCREENSHOT_DIR = ROOT / "outputs/screenshots"
REPORT_DIR = ROOT / "outputs/reports"

for directory in [
    TESTING_DIR,
    UPLOAD_DIR,
    VIDEO_DIR,
    SCREENSHOT_DIR,
    REPORT_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ================= APPLICATION =================

app = FastAPI(
    title="RoadVision AI",
    description="Intelligent Road Damage Detection",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ================= STATIC FILES =================

app.mount(
    "/media/testing",
    StaticFiles(directory=TESTING_DIR),
    name="testing"
)

app.mount(
    "/media/uploads",
    StaticFiles(directory=UPLOAD_DIR),
    name="uploads"
)

app.mount(
    "/media/videos",
    StaticFiles(directory=VIDEO_DIR),
    name="videos"
)

app.mount(
    "/media/screenshots",
    StaticFiles(directory=SCREENSHOT_DIR),
    name="screenshots"
)

app.mount(
    "/media/reports",
    StaticFiles(directory=REPORT_DIR),
    name="reports"
)


# ================= JOB MANAGEMENT =================

jobs = {}
jobs_lock = Lock()

# Only one GPU processing job at a time
executor = ThreadPoolExecutor(max_workers=1)

MAX_UPLOAD_SIZE = 500 * 1024 * 1024


class ProcessRequest(BaseModel):

    filename: str

    source: Literal["testing", "uploads"] = "testing"

    max_frames: int | None = Field(
        default=None,
        gt=0
    )

    force: bool = False


def get_video_path(filename, source):

    if not re.fullmatch(
        r"[A-Za-z0-9_.-]+\.mp4",
        filename
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid MP4 filename"
        )

    directory = (
        TESTING_DIR
        if source == "testing"
        else UPLOAD_DIR
    )

    path = directory / filename

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Video not found"
        )

    return path


def update_job(job_id, **kwargs):

    with jobs_lock:

        if job_id in jobs:
            jobs[job_id].update(kwargs)


# ================= RESULT HELPER =================

def build_result(video_path, source, max_frames=None):

    prefix = (
        f"preview_{max_frames}/"
        if max_frames
        else ""
    )

    stem = video_path.stem

    report_path = (
        REPORT_DIR / f"{prefix}{stem}.json"
    )

    if not report_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Processing report not found"
        )

    with open(
        report_path,
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    for pothole in report["potholes"]:

        screenshot = pothole.get("screenshot")

        pothole["screenshot_url"] = (
            "/" + screenshot.replace(
                "outputs/screenshots/",
                "media/screenshots/",
                1
            )
            if screenshot
            else None
        )

    return {
        "report": report,

        "original_video_url":
            f"/media/{source}/{video_path.name}",

        "processed_video_url":
            f"/media/videos/{prefix}{stem}.mp4",

        "json_report_url":
            f"/media/reports/{prefix}{stem}.json",

        "csv_report_url":
            f"/media/reports/{prefix}{stem}.csv"
    }


# ================= PROCESSING WORKER =================

def run_processing(job_id, request, video_path):

    # Live progress callback
    def progress_callback(stage, current, total):

        ratio = (
            max(0.0, min(1.0, current / total))
            if total > 0
            else 0.0
        )

        # AI detection and tracking: 0-80%
        if stage == "detection":

            progress = ratio * 80

            message = "Detecting and tracking potholes"

        # Existing detection cache
        elif stage == "cached":

            progress = 80

            message = "Using cached AI results"

        # Video rendering: 80-95%
        elif stage == "rendering":

            progress = 80 + ratio * 15

            message = "Rendering video and screenshots"

        # H.264 conversion: 95%
        elif stage == "encoding":

            progress = 95

            message = "Converting video to H.264"

        # Report generation: 99%
        elif stage == "reporting":

            progress = 99

            message = "Generating analytics and reports"

        else:

            return

        progress_data = {
            "progress": round(progress, 2),
            "stage": stage,
            "message": message
        }

        # Preserve frame counts during encoding and reporting
        if stage in ["detection", "cached", "rendering"]:

            progress_data.update({
                "current_frame": current,
                "total_frames": total
            })

        update_job(
            job_id,
            **progress_data
        )

    try:

        # Initialize processing job
        update_job(
            job_id,
            status="processing",
            progress=0,
            stage="initializing",
            current_frame=0,
            total_frames=0,
            message="Initializing inspection engine"
        )

        from .video_processor import process_video

        # Execute complete computer vision pipeline
        process_video(
            video_path,
            max_frames=request.max_frames,
            force=request.force,
            progress_callback=progress_callback
        )

        # Retrieve generated results
        result = build_result(
            video_path,
            request.source,
            request.max_frames
        )

        total_frames = result["report"]["summary"]["total_frames"]

        # Mark job as completed
        update_job(
            job_id,
            status="completed",
            progress=100,
            stage="completed",
            current_frame=total_frames,
            total_frames=total_frames,
            message="Video processing completed",
            result=result
        )

    except Exception as error:

        print(f"Processing error: {error}")

        update_job(
            job_id,
            status="failed",
            stage="failed",
            message=str(error)
        )


# ================= HEALTH API =================

@app.get("/api/health")
def health():

    import torch

    gpu_available = torch.cuda.is_available()

    return {
        "project": "RoadVision AI",
        "developer": "Muhammad Ali",
        "status": "online",
        "gpu_available": gpu_available,
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if gpu_available
            else None
        ),
        "detection_model": "YOLOv8s + SAHI",
        "tracking_model": "BoT-SORT"
    }


# ================= VIDEO LIST API =================

@app.get("/api/videos")
def list_videos():

    videos = []

    for source, directory in [
        ("testing", TESTING_DIR),
        ("uploads", UPLOAD_DIR)
    ]:

        for path in sorted(directory.glob("*.mp4")):

            videos.append({
                "filename": path.name,
                "source": source,
                "size_mb": round(
                    path.stat().st_size / (1024 ** 2),
                    2
                ),
                "url": f"/media/{source}/{path.name}",
                "processed": (
                    REPORT_DIR / f"{path.stem}.json"
                ).exists()
            })

    return {
        "total": len(videos),
        "videos": videos
    }


# ================= VIDEO UPLOAD API =================

@app.post("/api/upload", status_code=201)
def upload_video(file: UploadFile = File(...)):

    filename = file.filename or ""

    if not filename.lower().endswith(".mp4"):

        file.file.close()

        raise HTTPException(
            status_code=400,
            detail="Only MP4 videos are supported"
        )

    safe_name = f"upload_{uuid4().hex}.mp4"

    path = UPLOAD_DIR / safe_name

    total_size = 0

    try:

        with open(path, "wb") as destination:

            while chunk := file.file.read(1024 * 1024):

                total_size += len(chunk)

                if total_size > MAX_UPLOAD_SIZE:

                    raise HTTPException(
                        status_code=413,
                        detail="Maximum video size is 500 MB"
                    )

                destination.write(chunk)

        if total_size == 0:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

    except Exception:

        path.unlink(missing_ok=True)
        raise

    finally:

        file.file.close()

    return {
        "message": "Video uploaded successfully",
        "filename": safe_name,
        "original_filename": filename,
        "source": "uploads",
        "size_mb": round(total_size / (1024 ** 2), 2),
        "url": f"/media/uploads/{safe_name}"
    }


# ================= PROCESS VIDEO API =================

@app.post("/api/process", status_code=202)
def start_processing(request: ProcessRequest):

    video_path = get_video_path(
        request.filename,
        request.source
    )

    job_id = uuid4().hex

    # Initialize job with progress information
    with jobs_lock:

        jobs[job_id] = {
            "job_id": job_id,
            "filename": request.filename,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "current_frame": 0,
            "total_frames": 0,
            "message": "Waiting for processing",
            "result": None
        }

    # Submit processing job
    executor.submit(
        run_processing,
        job_id,
        request,
        video_path
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "current_frame": 0,
        "total_frames": 0,
        "message": "Processing job created"
    }


# ================= JOB STATUS API =================

@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):

    with jobs_lock:

        if job_id not in jobs:

            raise HTTPException(
                status_code=404,
                detail="Job not found"
            )

        return jobs[job_id].copy()


# ================= EXISTING RESULTS API =================

@app.get("/api/results/{filename}")
def get_results(
    filename: str,
    source: Literal["testing", "uploads"] = "testing",
    max_frames: int | None = None
):

    if max_frames is not None and max_frames <= 0:

        raise HTTPException(
            status_code=400,
            detail="max_frames must be positive"
        )

    video_path = get_video_path(filename, source)

    return build_result(
        video_path,
        source,
        max_frames
    )
