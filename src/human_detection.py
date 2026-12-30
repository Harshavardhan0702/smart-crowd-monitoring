
import cv2
from ultralytics import YOLO
from collections import defaultdict
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = BASE_DIR / "data" / "videos" / "crowd.mp4"

MODEL_PATH = "yolov8s.pt"

CONFIDENCE = 0.30
IMAGE_SIZE = 1280

# ==========================================
# 2. LOAD YOLO MODEL
# ==========================================

print("Loading YOLOv8s model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully!")

# ==========================================
# 3. OPEN CCTV VIDEO
# ==========================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    print("ERROR: Cannot open CCTV video")
    exit()

print("CCTV video opened successfully!")

# ==========================================
# 4. CROWD MONITORING VARIABLES
# ==========================================

entry_count = 0
exit_count = 0

track_history = defaultdict(list)

counted_ids = set()

# Virtual counting line
line_y = 540

# Crowd density thresholds
LOW_LIMIT = 5
MEDIUM_LIMIT = 15

print("Smart Crowd Monitoring Started!")

# ==========================================
# 5. PROCESS CCTV VIDEO
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video processing completed!")
        break

    height, width = frame.shape[:2]

    # Keep counting line inside video
    line_y = min(line_y, height - 1)

    # Draw virtual counting line
    cv2.line(
        frame,
        (0, line_y),
        (width, line_y),
        (255, 0, 0),
        3
    )

    # ======================================
    # YOLO DETECTION + BYTETRACK
    # ======================================

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=CONFIDENCE,
        iou=0.50,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    current_count = 0

    # ======================================
    # PROCESS DETECTED PEOPLE
    # ======================================

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            if box.id is None:
                continue

            track_id = int(box.id[0])

            # Bounding box coordinates
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            # Calculate centre point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            current_count += 1

            # ==================================
            # TRACKING HISTORY
            # ==================================

            track_history[track_id].append(center_y)

            if len(track_history[track_id]) > 2:
                track_history[track_id].pop(0)

            # ==================================
            # ENTRY AND EXIT COUNTING
            # ==================================

            if len(track_history[track_id]) == 2:

                previous_y = track_history[track_id][0]
                current_y = track_history[track_id][1]

                if track_id not in counted_ids:

                    # Top to bottom = Entry
                    if previous_y < line_y <= current_y:

                        entry_count += 1
                        counted_ids.add(track_id)

                    # Bottom to top = Exit
                    elif previous_y > line_y >= current_y:

                        exit_count += 1
                        counted_ids.add(track_id)

            # ==================================
            # DRAW DETECTION BOX
            # ==================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Display tracking ID
            cv2.putText(
                frame,
                f"ID: {track_id}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Draw centre point
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

    # ======================================
    # 6. CROWD DENSITY CLASSIFICATION
    # ======================================

    if current_count <= LOW_LIMIT:

        density = "LOW"
        density_color = (0, 255, 0)

    elif current_count <= MEDIUM_LIMIT:

        density = "MEDIUM"
        density_color = (0, 255, 255)

    else:

        density = "HIGH"
        density_color = (0, 0, 255)

    # ======================================
    # 7. DISPLAY CROWD STATISTICS
    # ======================================

    cv2.putText(
        frame,
        f"Current People: {current_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Entry: {entry_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Exit: {exit_count}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Crowd Density: {density}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        density_color,
        2
    )

    # High density warning
    if density == "HIGH":

        cv2.putText(
            frame,
            "WARNING: HIGH CROWD DENSITY!",
            (20, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # ======================================
    # 8. DISPLAY VIDEO
    # ======================================

    cv2.imshow(
        "Smart Crowd Monitoring System",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# 9. RELEASE RESOURCES
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("\n========== FINAL CROWD REPORT ==========")
print("Total Entry:", entry_count)
print("Total Exit:", exit_count)
print("========================================")
