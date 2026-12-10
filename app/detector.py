
import cv2
import math
import numpy as np

from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from .config import (
    MODEL_PATH,
    DEVICE,
    CONFIDENCE,
    IMAGE_SIZE,
    SLICE_HEIGHT,
    SLICE_WIDTH,
    OVERLAP_RATIO,
    DETECTION_MODE
)


# ================= FILTERING SETTINGS =================

FINAL_CONFIDENCE = 0.25
DUPLICATE_IOU_THRESHOLD = 0.65
MIN_BOX_SIZE = 2


class PotholeDetector:

    def __init__(self, mode=DETECTION_MODE, road_roi=None):

        self.mode = mode

        # Optional normalized road polygon
        # Coordinates must be between 0 and 1
        self.road_roi = road_roi

        if mode == "sahi":

            self.model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=str(MODEL_PATH),
                confidence_threshold=CONFIDENCE,
                device=DEVICE,
                image_size=640
            )

        elif mode == "standard":

            self.model = YOLO(str(MODEL_PATH))

        else:

            raise ValueError("Invalid detection mode")

    # ================= MAIN DETECTION =================

    def detect(self, frame):

        if self.mode == "sahi":

            detections = self.detect_sahi(frame)

        else:

            detections = self.detect_standard(frame)

        detections = self.filter_detections(
            detections,
            frame
        )

        detections = self.remove_duplicates(detections)

        return detections

    # ================= STANDARD YOLO =================

    def detect_standard(self, frame):

        result = self.model.predict(
            frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            verbose=False
        )[0]

        detections = []

        for box in result.boxes:

            detections.append({
                "bbox": box.xyxy[0].tolist(),
                "confidence": float(box.conf.item()),
                "class": "Pothole"
            })

        return detections

    # ================= SAHI DETECTION =================

    def detect_sahi(self, frame):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = get_sliced_prediction(
            image=rgb_frame,
            detection_model=self.model,
            slice_height=SLICE_HEIGHT,
            slice_width=SLICE_WIDTH,
            overlap_height_ratio=OVERLAP_RATIO,
            overlap_width_ratio=OVERLAP_RATIO,
            perform_standard_pred=True,
            verbose=0
        )

        detections = []

        for prediction in result.object_prediction_list:

            detections.append({
                "bbox": prediction.bbox.to_xyxy(),
                "confidence": float(prediction.score.value),
                "class": prediction.category.name
            })

        return detections

    # ================= ROAD ROI =================

    def get_roi_polygon(self, frame):

        if self.road_roi is None:
            return None

        height, width = frame.shape[:2]

        points = np.asarray(
            self.road_roi,
            dtype=np.float32
        )

        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 3
            or not np.isfinite(points).all()
            or np.any(points < 0)
            or np.any(points > 1)
        ):
            raise ValueError("Invalid road ROI polygon")

        polygon = points * np.array(
            [width - 1, height - 1],
            dtype=np.float32
        )

        return polygon.astype(np.int32)

    def inside_road(self, bbox, polygon):

        if polygon is None:
            return True

        x1, y1, x2, y2 = bbox

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        result = cv2.pointPolygonTest(
            polygon,
            (float(center_x), float(center_y)),
            False
        )

        return result >= 0

    # ================= DETECTION FILTERING =================

    def filter_detections(self, detections, frame):

        height, width = frame.shape[:2]

        polygon = self.get_roi_polygon(frame)

        filtered = []

        for detection in detections:

            confidence = float(detection["confidence"])

            # Reject weak detections
            if not math.isfinite(confidence):
                continue

            if confidence < FINAL_CONFIDENCE:
                continue

            # Validate bounding box coordinates
            bbox = list(map(float, detection["bbox"]))

            if len(bbox) != 4:
                continue

            if not all(math.isfinite(v) for v in bbox):
                continue

            x1, y1, x2, y2 = bbox

            # Keep coordinates inside the frame
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            box_width = x2 - x1
            box_height = y2 - y1

            # Reject invalid boxes, not small potholes
            if (
                box_width < MIN_BOX_SIZE
                or box_height < MIN_BOX_SIZE
            ):
                continue

            bbox = [x1, y1, x2, y2]

            # Reject detections outside the road ROI
            if not self.inside_road(bbox, polygon):
                continue

            filtered.append({
                "bbox": bbox,
                "confidence": confidence,
                "class": "Pothole"
            })

        return filtered

    # ================= IOU CALCULATION =================

    @staticmethod
    def calculate_iou(box_a, box_b):

        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection_width = max(0, ix2 - ix1)
        intersection_height = max(0, iy2 - iy1)

        intersection = (
            intersection_width * intersection_height
        )

        area_a = (
            (ax2 - ax1) * (ay2 - ay1)
        )

        area_b = (
            (bx2 - bx1) * (by2 - by1)
        )

        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    # ================= DUPLICATE REMOVAL =================

    def remove_duplicates(self, detections):

        if not detections:
            return []

        # Keep higher-confidence detections first
        detections = sorted(
            detections,
            key=lambda item: item["confidence"],
            reverse=True
        )

        selected = []

        for detection in detections:

            duplicate = False

            for existing in selected:

                iou = self.calculate_iou(
                    detection["bbox"],
                    existing["bbox"]
                )

                if iou >= DUPLICATE_IOU_THRESHOLD:

                    duplicate = True
                    break

            if not duplicate:
                selected.append(detection)

        return selected
