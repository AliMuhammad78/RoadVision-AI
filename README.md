# RoadVision AI

**AI-powered road inspection, pothole detection, tracking and visual analytics.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-v8s-00B8D4)
![SAHI](https://img.shields.io/badge/SAHI-Sliced%20Inference-0891B2)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=black)

RoadVision AI is a computer vision application that analyzes road footage, detects potholes, tracks estimated object identities across frames, and generates annotated videos, photographic evidence and structured inspection reports. It combines a pretrained YOLOv8s pothole detector with SAHI sliced inference and BoT-SORT tracking, without additional model fine-tuning.

The project explores how existing computer vision models can be integrated into a practical, GPU-accelerated road inspection workflow with a professional web dashboard.

**Developed by Muhammad Ali**

## Key features

- **Pothole detection:** Pretrained YOLOv8s with configurable confidence and inference settings.
- **Small-object detection:** SAHI processes overlapping image slices to help detect smaller and distant potholes.
- **Object tracking:** BoT-SORT associates detections across frames, with camera-motion compensation and track confirmation.
- **Road ROI filtering:** Optional video-specific polygons restrict detections to selected road regions.
- **Professional video overlays:** Custom bounding boxes, collision-aware labels, confidence scores, track IDs, counters and branded HUD.
- **Detection caching:** JSON frame-level results can be reused for visualization and reporting without repeating compatible AI inference.
- **Evidence collection:** Highest-confidence cropped image for each reported track.
- **Analytics and reporting:** Per-video CSV/JSON reports and combined batch summaries.
- **Web dashboard:** Video upload, inspection controls, progress monitoring, side-by-side playback, evidence gallery and report downloads.
- **Batch processing:** Process multiple videos through the command-line interface.
- **Browser-compatible export:** H.264 MP4 conversion with FFmpeg.

## System architecture

```mermaid
flowchart TD
    A[Road video] --> B[YOLOv8s and SAHI]
    B --> C[Confidence, ROI and duplicate filtering]
    C --> D[BoT-SORT tracking]
    D --> E[JSON detection cache]
    E --> F[Custom video renderer]
    E --> G[Evidence and analytics]
    F --> H[FFmpeg H.264 export]
    G --> I[CSV and JSON reports]
    H --> J[FastAPI]
    I --> J
    J --> K[React dashboard]
    K --> J
```

The backend queues one GPU processing job at a time. Cached results separate expensive inference from video rendering and reporting, allowing visual improvements without repeating detection when the cache signature remains unchanged.

## Technology stack

| Layer | Technology |
| --- | --- |
| Programming language | Python 3.11, JavaScript |
| Detection | Ultralytics YOLOv8s |
| Sliced inference | SAHI |
| Tracking | BoT-SORT, LAP |
| Deep learning | PyTorch, CUDA, cuDNN |
| Video processing | OpenCV, FFmpeg |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite, custom CSS |
| Data and reports | NumPy, JSON, CSV |
| Development environment | WSL2, Ubuntu, Conda |

## Project structure

```text
Roadvision-AI/
├── app/
│   ├── __init__.py
│   ├── main.py                # CLI and batch processing
│   ├── config.py              # Model, paths and road ROI settings
│   ├── detector.py            # YOLO / SAHI detection and filtering
│   ├── tracker.py             # BoT-SORT and track counting
│   ├── cache_manager.py       # Frame-level AI cache
│   ├── visualizer.py          # Branded video overlays
│   ├── video_processor.py     # Pipeline orchestration
│   ├── video_encoder.py       # H.264 conversion
│   ├── report_generator.py    # Evidence and analytics
│   └── api.py                 # FastAPI endpoints and jobs
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── api.js
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── package.json
│   ├── vite.config.js
│   └── index.html
├── data/
│   ├── images/
│   └── videos/
│       ├── testing/
│       ├── demo/
│       └── uploads/
├── models/
├── outputs/
│   ├── cache/
│   ├── videos/
│   ├── screenshots/
│   └── reports/
├── utils/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

Model weights, local input footage and generated outputs are intentionally excluded from Git. Some directories are created automatically at runtime or may need to be created after cloning.

## Getting started

### 1. Prerequisites

- Python 3.11 and Conda (recommended)
- NVIDIA GPU and a compatible driver for the configured CUDA pipeline
- FFmpeg with the `libx264` encoder
- Node.js and npm for the frontend
- Linux or WSL2 (the tested environment)

### 2. Set up the Python environment

Clone or download this repository, open its root directory and run:

```bash
conda create -n roadvision python=3.11 -y
conda activate roadvision
```

Install a compatible CUDA-enabled PyTorch and torchvision pair using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/). The tested versions are listed in `requirements.txt`; adapt those two pins if your system requires a different compatible pair.

```bash
python -m pip install -r requirements.txt
```

Verify GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"
```

The current configuration uses `cuda:0`. A CPU-only setup requires changing `DEVICE` in `app/config.py` and has not been benchmarked.

If cuDNN sublibraries fail to load under Linux/WSL2 with pip-installed NVIDIA libraries, the following workaround was used in the tested Conda environment:

```bash
export LD_LIBRARY_PATH="$(find "$CONDA_PREFIX/lib/python3.11/site-packages/nvidia" -type d -name lib | paste -sd:):${LD_LIBRARY_PATH:-}"
```

### 3. Install FFmpeg

On Ubuntu/WSL2:

```bash
sudo apt update
sudo apt install ffmpeg -y
ffmpeg -encoders 2>/dev/null | grep libx264
```

### 4. Prepare model and input videos

```bash
mkdir -p models data/videos/{testing,demo,uploads} data/images
```

The project uses pretrained pothole-specific YOLOv8s weights from [Samdutse/pothole-yolov8](https://huggingface.co/Samdutse/pothole-yolov8). Review the source and applicable model terms before downloading or redistributing weights. Obtain the trusted weights file and save it as:

```text
models/pothole_yolov8s.pt
```

Place original MP4 road videos that you have permission to use in `data/videos/testing/`. Example filenames: `road_01.mp4`, `road_02.mp4`, etc. The included ROI polygons were configured for the original test footage; disable or adjust them in `app/config.py` before using different footage with the same filenames.

### 5. Start the web application

**Terminal 1 — Backend (from project root)**

```bash
conda activate roadvision
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend (from project root)**

```bash
cd frontend
npm install
npm run dev
```

| Service | Local URL |
| --- | --- |
| React dashboard | http://localhost:5173 |
| FastAPI Swagger documentation | http://localhost:8000/docs |
| System health | http://localhost:8000/api/health |

Select a video in the dashboard and choose a preview or full inspection. Leave forced inference disabled to reuse compatible cached results.

## Command-line usage

Run these commands from the repository root in the configured Python environment.

```bash
# Quick preview
python -m app.main --video road_04.mp4 --max-frames 30

# Process one complete video
python -m app.main --video road_04.mp4

# Process all MP4 testing videos and generate batch reports
python -m app.main --all

# Regenerate AI results when necessary
python -m app.main --video road_04.mp4 --force
```

Do not run a CLI batch and a web processing job concurrently on the same GPU. Preview outputs are stored separately from full-video outputs.

## API reference

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/api/health` | System and GPU information |
| GET | `/api/videos` | List available videos |
| POST | `/api/upload` | Upload an MP4 video (up to 500 MB) |
| POST | `/api/process` | Queue an inspection job |
| GET | `/api/jobs/{job_id}` | Job status, stage and progress |
| GET | `/api/results/{filename}` | Retrieve saved inspection results |

Example processing request:

```json
{
  "filename": "road_04.mp4",
  "source": "testing",
  "max_frames": 30,
  "force": false
}
```

Job progress is frame-based for detection and rendering and stage-based for encoding and reporting. Job state is held in memory for the current server session.

## Experimental results

The final batch run processed six videos with varying camera perspectives and resolutions, including 4K footage, without additional fine-tuning.

### Batch summary

| Metric | Observed result |
| --- | ---: |
| Videos processed | 6 |
| Frames analyzed | 4,410 |
| Original footage duration | 158.19 seconds |
| Estimated pothole tracks | 684 |
| Evidence crops saved | 684 |
| Frame-level detections | 70,477 |
| AI cache-generation time | 1,839.42 seconds (30m 39s) |
| Aggregate AI processing speed | 2.40 FPS |
| Additional model fine-tuning | None |

### Per-video performance

| Video | Resolution | Frames | Estimated tracks | Mean detection confidence | AI time (s) | AI FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| road_01 | 768 × 432 | 369 | 11 | 47.66% | 23.60 | 15.63 |
| road_02 | 1280 × 720 | 692 | 106 | 51.32% | 84.48 | 8.19 |
| road_03 | 640 × 360 | 608 | 6 | 55.77% | 15.50 | 39.22 |
| road_04 | 1920 × 1080 | 675 | 186 | 52.50% | 112.49 | 6.00 |
| road_05 | 3840 × 2160 | 1,070 | 157 | 59.77% | 780.29 | 1.37 |
| road_06 | 2160 × 3840 | 996 | 218 | 55.54% | 823.06 | 1.21 |
| **Total** | — | **4,410** | **684** | — | **1,839.42** | **2.40** |

### Tested hardware and software

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM) |
| Python | 3.11.18 |
| PyTorch | 2.15.0, CUDA 13.2 build |
| Ultralytics | 8.4.219 |
| SAHI | 0.14.2 |
| FFmpeg | 6.1.1 |
| Environment | WSL2 Ubuntu |

### Findings

- Higher inference resolution and SAHI improved small-pothole visibility in qualitative development tests.
- The two 4K videos accounted for approximately 87% of the reported AI processing time, illustrating the computational cost of sliced inference at high resolutions.
- All six videos completed the batch pipeline, producing annotated videos, evidence crops and structured reports.

**Interpretation:** Tracks are estimates based on tracker identities, not verified counts of physical potholes. Frame-level detections include repeated observations across frames. Confidence is a model score, not measured detection accuracy. The timing covers AI cache generation, including detection and tracking, rather than the complete export workflow. These are local experimental results, not a standardized benchmark or independent validation.

## Generated outputs

| Directory | Contents |
| --- | --- |
| `outputs/cache/` | Frame-level detection and tracking JSON |
| `outputs/videos/visualized/` | Branded H.264 MP4 inspection videos |
| `outputs/screenshots/` | Best-confidence evidence crops per reported track |
| `outputs/reports/` | Individual CSV/JSON reports and batch summaries |

## Limitations and future work

- Small, distant, water-filled or partially occluded potholes may still be missed; road textures and other objects may produce false detections.
- Tracking fragmentation and false positives can inflate counts; tracks are not deduplicated across videos.
- Fixed ROI polygons may be unsuitable for moving or rotating cameras.
- SAHI can be too slow for real-time processing at high resolutions on the tested GPU.
- Precision, recall, mAP and tracking accuracy have not been measured against annotated ground truth.
- Pothole depth and physical dimensions are not estimated by the current system.
- The dashboard is intended for local use; public deployment would require authentication, stronger validation and persistent job management.

Potential extensions include dynamic road segmentation, improved association and deduplication, inference acceleration, annotated evaluation, region-specific fine-tuning, GPS mapping and severity assessment using suitable data.

## Acknowledgments and licensing

- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLO and BoT-SORT integration
- [SAHI](https://github.com/obss/sahi) — sliced inference
- [Samdutse/pothole-yolov8](https://huggingface.co/Samdutse/pothole-yolov8) — pretrained pothole weights
- [OpenCV](https://opencv.org/), [PyTorch](https://pytorch.org/), [FFmpeg](https://ffmpeg.org/), [FastAPI](https://fastapi.tiangolo.com/) and [React](https://react.dev/)

Ultralytics is distributed under AGPL-3.0 with an alternative enterprise license. Review the [Ultralytics licensing terms](https://www.ultralytics.com/license), the pretrained model's applicable terms and footage permissions before publishing or redistributing this project. The repository's own license should be selected and added separately in compliance with upstream requirements. Third-party weights and footage are not bundled.

## Developer

**Muhammad Ali**  
Computer Science | Artificial Intelligence | Machine Learning | Deep Learning | Computer Vision

---

**RoadVision AI — See the damage. Understand the road.**
