
import cv2

from .config import (
    PROJECT_NAME,
    DEVELOPER_NAME,
    DETECTION_MODE
)


class RoadVisualizer:

    def __init__(self, width, height):

        self.width = width
        self.height = height

        self.scale = max(0.25, width / 1280)

        self.header = max(48, int(80 * self.scale))
        self.footer = max(65, int(105 * self.scale))

        total_height = height + self.header + self.footer

        self.output_size = (
            width + width % 2,
            total_height + total_height % 2
        )

        # OpenCV BGR colors
        self.cyan = (238, 211, 34)
        self.white = (245, 245, 245)
        self.green = (100, 220, 80)
        self.amber = (40, 190, 255)
        self.dark = (34, 20, 11)
        self.gray = (170, 160, 148)
        self.line_color = (65, 48, 32)

        self.font = cv2.FONT_HERSHEY_SIMPLEX

        self.label_positions = []

    # ================= TEXT UTILITIES =================

    def text(
        self,
        frame,
        text,
        position,
        size=0.6,
        color=None,
        bold=False,
        max_width=None,
        align="left"
    ):

        text = str(text)

        font_size = size * self.scale

        thickness = max(
            1,
            round(self.scale * (2 if bold else 1))
        )

        (tw, th), baseline = cv2.getTextSize(
            text,
            self.font,
            font_size,
            thickness
        )

        # Automatically fit text inside available width
        if max_width is not None and tw > max_width:

            font_size *= max_width / max(tw, 1)

            (tw, th), baseline = cv2.getTextSize(
                text,
                self.font,
                font_size,
                thickness
            )

        x, y = position

        if align == "right":
            x -= tw

        elif align == "center":
            x -= tw // 2

        cv2.putText(
            frame,
            text,
            (int(x), int(y)),
            self.font,
            font_size,
            color if color is not None else self.white,
            thickness,
            cv2.LINE_AA
        )

    # ================= COLLISION DETECTION =================

    @staticmethod
    def rectangles_overlap(box_a, box_b, padding=3):

        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        return not (
            ax2 + padding <= bx1
            or bx2 + padding <= ax1
            or ay2 + padding <= by1
            or by2 + padding <= ay1
        )

    # ================= BOUNDING BOX VALIDATION =================

    def get_valid_bbox(self, frame, detection):

        x1, y1, x2, y2 = map(
            int, detection["bbox"]
        )

        h, w = frame.shape[:2]

        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    # ================= CUSTOM BOUNDING BOX =================

    def draw_detection(self, frame, detection):

        bbox = self.get_valid_bbox(
            frame,
            detection
        )

        if bbox is None:
            return

        x1, y1, x2, y2 = bbox

        track_id = detection.get("track_id")

        color = (
            self.cyan
            if track_id is not None
            else self.amber
        )

        box_width = x2 - x1
        box_height = y2 - y1

        small_box = (
            min(box_width, box_height)
            < 25 * self.scale
        )

        thickness = (
            1 if small_box
            else max(1, round(2 * self.scale))
        )

        corner_length = max(
            1,
            min(
                int(18 * self.scale),
                box_width // 3,
                box_height // 3
            )
        )

        # Subtle transparent highlighting
        roi = frame[y1:y2 + 1, x1:x2 + 1]

        if roi.size > 0:

            overlay = roi.copy()
            overlay[:] = color

            alpha = 0.05 if small_box else 0.10

            cv2.addWeighted(
                overlay,
                alpha,
                roi,
                1.0 - alpha,
                0,
                roi
            )

        # Thin bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            1
        )

        # Futuristic corner markers
        corners = [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1)
        ]

        for x, y, dx, dy in corners:

            cv2.line(
                frame,
                (x, y),
                (x + dx * corner_length, y),
                color,
                thickness,
                cv2.LINE_AA
            )

            cv2.line(
                frame,
                (x, y),
                (x, y + dy * corner_length),
                color,
                thickness,
                cv2.LINE_AA
            )

    # ================= SMART LABEL POSITIONING =================

    def find_label_position(
        self,
        bbox,
        label_width,
        label_height,
        frame_width,
        frame_height
    ):

        x1, y1, x2, y2 = bbox

        gap = max(2, int(4 * self.scale))

        # Possible positions around the pothole
        candidates = [

            # Above left
            (x1, y1 - label_height - gap),

            # Above right
            (x2 - label_width, y1 - label_height - gap),

            # Below left
            (x1, y2 + gap),

            # Below right
            (x2 - label_width, y2 + gap),

            # Right side
            (x2 + gap, y1),

            # Left side
            (x1 - label_width - gap, y1)
        ]

        if (
            label_width > frame_width
            or label_height > frame_height
        ):
            return None

        for x, y in candidates:

            x = max(
                0,
                min(x, frame_width - label_width)
            )

            y = max(
                0,
                min(y, frame_height - label_height)
            )

            candidate = (
                x,
                y,
                x + label_width,
                y + label_height
            )

            # Do not cover the associated pothole
            if self.rectangles_overlap(
                candidate,
                bbox,
                padding=0
            ):
                continue

            # Avoid overlapping existing labels
            occupied = any(
                self.rectangles_overlap(
                    candidate,
                    existing
                )
                for existing in self.label_positions
            )

            if not occupied:

                self.label_positions.append(candidate)

                return candidate

        # Skip label if no suitable space exists
        return None

    # ================= DRAW DETECTION LABEL =================

    def draw_label(self, frame, detection):

        bbox = self.get_valid_bbox(
            frame,
            detection
        )

        if bbox is None:
            return

        confidence = detection["confidence"]
        track_id = detection.get("track_id")

        h, w = frame.shape[:2]

        color = (
            self.cyan
            if track_id is not None
            else self.amber
        )

        if track_id is not None:

            label = f"#{track_id:03d} | {confidence:.0%}"

        else:

            label = f"Pothole | {confidence:.0%}"

        font_size = max(
            0.30,
            0.42 * self.scale
        )

        (tw, th), baseline = cv2.getTextSize(
            label,
            self.font,
            font_size,
            1
        )

        padding = max(
            3,
            int(5 * self.scale)
        )

        label_width = tw + padding * 2

        label_height = (
            th + baseline + padding * 2
        )

        position = self.find_label_position(
            bbox,
            label_width,
            label_height,
            w,
            h
        )

        if position is None:
            return

        lx1, ly1, lx2, ly2 = position

        # Draw a subtle connection to the bounding box
        x1, y1, x2, y2 = bbox

        label_center = (
            (lx1 + lx2) // 2,
            (ly1 + ly2) // 2
        )

        box_center = (
            (x1 + x2) // 2,
            (y1 + y2) // 2
        )

        # Find nearest points on the two rectangles
        label_anchor = (
            max(lx1, min(box_center[0], lx2)),
            max(ly1, min(box_center[1], ly2))
        )

        box_anchor = (
            max(x1, min(label_center[0], x2)),
            max(y1, min(label_center[1], y2))
        )

        cv2.line(
            frame,
            label_anchor,
            box_anchor,
            color,
            1,
            cv2.LINE_AA
        )

        # Dark label background
        cv2.rectangle(
            frame,
            (lx1, ly1),
            (lx2 - 1, ly2 - 1),
            self.dark,
            -1
        )

        # Colored accent
        cv2.rectangle(
            frame,
            (lx1, ly1),
            (
                lx1 + max(1, int(2 * self.scale)),
                ly2 - 1
            ),
            color,
            -1
        )

        cv2.putText(
            frame,
            label,
            (
                lx1 + padding,
                ly1 + padding + th
            ),
            self.font,
            font_size,
            color,
            1,
            cv2.LINE_AA
        )

    # ================= HEADER =================

    def draw_header(self, frame):

        s = self.scale
        w = frame.shape[1]

        margin = max(8, int(25 * s))

        # Project title
        self.text(
            frame,
            PROJECT_NAME.upper(),
            (margin, int(self.header * 0.44)),
            size=1.05,
            color=self.cyan,
            bold=True,
            max_width=int(w * 0.58)
        )

        self.text(
            frame,
            "INTELLIGENT ROAD INSPECTION",
            (margin, int(self.header * 0.78)),
            size=0.43,
            color=self.gray,
            max_width=int(w * 0.58)
        )

        # AI status
        self.text(
            frame,
            "AI INSPECTION",
            (w - margin, int(self.header * 0.44)),
            size=0.65,
            color=self.green,
            bold=True,
            align="right",
            max_width=int(w * 0.30)
        )

        model_name = (
            "YOLOv8s + SAHI"
            if DETECTION_MODE == "sahi"
            else "YOLOv8s"
        )

        self.text(
            frame,
            model_name,
            (w - margin, int(self.header * 0.78)),
            size=0.43,
            color=self.gray,
            align="right",
            max_width=int(w * 0.30)
        )

        # Header separator
        cv2.line(
            frame,
            (0, self.header - 1),
            (w - 1, self.header - 1),
            self.cyan,
            max(1, int(s))
        )

    # ================= STATISTICS PANEL =================

    def draw_statistics(
        self,
        frame,
        visible,
        total,
        fps
    ):

        s = self.scale
        w = frame.shape[1]

        footer_y = self.header + self.height

        stats = [

            (
                "EST. UNIQUE TRACKS",
                f"{total:03d}",
                self.cyan
            ),

            (
                "VISIBLE DETECTIONS",
                f"{visible:02d}",
                self.cyan
            ),

            (
                "PROCESSING FPS",
                f"{fps:.1f}",
                self.green
            ),

            (
                "DEVELOPED BY",
                DEVELOPER_NAME,
                self.white
            )
        ]

        column_width = w / len(stats)

        margin = max(5, int(20 * s))

        for i, (label, value, color) in enumerate(stats):

            x = int(i * column_width + margin)

            max_width = max(
                1,
                int(column_width - margin * 2)
            )

            # Column heading
            self.text(
                frame,
                label,
                (
                    x,
                    footer_y + int(self.footer * 0.22)
                ),
                size=0.43,
                color=self.gray,
                max_width=max_width
            )

            # Statistic value
            self.text(
                frame,
                value,
                (
                    x,
                    footer_y + int(self.footer * 0.50)
                ),
                size=0.75 if i == 3 else 1.0,
                color=color,
                bold=True,
                max_width=max_width
            )

            # Vertical column separator
            if i < len(stats) - 1:

                line_x = int(
                    (i + 1) * column_width
                )

                cv2.line(
                    frame,
                    (
                        line_x,
                        footer_y + int(self.footer * 0.12)
                    ),
                    (
                        line_x,
                        footer_y + int(self.footer * 0.55)
                    ),
                    self.line_color,
                    1
                )

    # ================= VIDEO PROGRESS BAR =================

    def draw_progress(
        self,
        frame,
        frame_number,
        total_frames
    ):

        s = self.scale

        h, w = frame.shape[:2]

        progress = (
            max(
                0.0,
                min(1.0, frame_number / total_frames)
            )
            if total_frames > 0
            else 0.0
        )

        margin = max(
            6,
            int(20 * s)
        )

        bar_y = h - int(self.footer * 0.32)

        bar_height = max(
            2,
            int(4 * s)
        )

        available_width = max(
            0,
            w - 2 * margin
        )

        # Progress bar background
        cv2.rectangle(
            frame,
            (margin, bar_y),
            (
                w - margin,
                bar_y + bar_height
            ),
            self.line_color,
            -1
        )

        # Filled progress
        filled_width = int(
            available_width * progress
        )

        if filled_width > 0:

            cv2.rectangle(
                frame,
                (margin, bar_y),
                (
                    margin + filled_width,
                    bar_y + bar_height
                ),
                self.cyan,
                -1
            )

        # Footer status
        self.text(
            frame,
            "GPU ACCELERATED | BOT-SORT",
            (
                margin,
                h - int(self.footer * 0.10)
            ),
            size=0.40,
            color=self.gray,
            max_width=int(w * 0.48)
        )

        self.text(
            frame,
            (
                f"FRAME {frame_number}/{total_frames}"
                f" | {progress:.0%}"
            ),
            (
                w - margin,
                h - int(self.footer * 0.10)
            ),
            size=0.40,
            color=self.gray,
            align="right",
            max_width=int(w * 0.42)
        )

    # ================= COMPLETE HUD =================

    def draw_hud(
        self,
        frame,
        visible,
        total,
        fps,
        frame_number,
        total_frames
    ):

        self.draw_header(frame)

        self.draw_statistics(
            frame,
            visible,
            total,
            fps
        )

        self.draw_progress(
            frame,
            frame_number,
            total_frames
        )

    # ================= MAIN RENDERING =================

    def render(
        self,
        frame,
        detections,
        total,
        fps,
        frame_number,
        total_frames
    ):

        frame = frame.copy()

        # Reset label positions for every frame
        self.label_positions = []

        # Higher-confidence detections get label priority
        ordered_detections = sorted(
            detections,
            key=lambda d: (
                d["confidence"],
                d.get("track_id") is not None
            ),
            reverse=True
        )

        # First draw all bounding boxes
        for detection in ordered_detections:

            self.draw_detection(
                frame,
                detection
            )

        # Then place labels without overlapping each other
        for detection in ordered_detections:

            self.draw_label(
                frame,
                detection
            )

        out_w, out_h = self.output_size

        # Add header and footer outside original footage
        canvas = cv2.copyMakeBorder(
            frame,
            self.header,
            out_h - self.header - self.height,
            0,
            out_w - self.width,
            cv2.BORDER_CONSTANT,
            value=self.dark
        )

        # Render dashboard
        self.draw_hud(
            canvas,
            len(detections),
            total,
            fps,
            frame_number,
            total_frames
        )

        return canvas
