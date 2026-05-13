from ultralytics import YOLO
import cv2
import numpy as np
import os
import re

# Video file to test
video_filename = "19.mp4"  # Specific video file for testing

# --- Paths ---
video_path = os.path.join("Videos for testing", video_filename)
output_filename = f"{os.path.splitext(video_filename)[0]}_output_v3.mp4"
output_path = os.path.join("Video output", output_filename)

# Use the trained model from runs directory
model = YOLO(r"runs\detect\yolov8m_v3\weights\best.pt")

cap = cv2.VideoCapture(video_path)

# Check if video opened successfully
if not cap.isOpened():
    print(f"Error: Could not open video file {video_path}")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
os.makedirs("Video output", exist_ok=True)  # Ensure output directory exists
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# --- Log file setup ---
log_dir = "saved logs"
os.makedirs(log_dir, exist_ok=True)
log_filename = f"{os.path.splitext(video_filename)[0]}_log.txt"
log_path = os.path.join(log_dir, log_filename)

track_history = {}
# Classes from data.yaml representing accident states
accident_classes = {"car_headon", "car_side", "car_rearend", "car_rollover"}

# --- Scrolling variables ---
scroll_offset = 0
lines_per_page = 20
total_lines = 0
log_height = 600
log_width = 400


# Mouse scroll callback
def mouse_scroll(event, x, y, flags, param):
    global scroll_offset, total_lines, lines_per_page
    if event == cv2.EVENT_MOUSEWHEEL:
        if flags > 0:  # scroll up
            if scroll_offset > 0:
                scroll_offset -= 1
        else:  # scroll down
            if scroll_offset < max(0, total_lines - lines_per_page):
                scroll_offset += 1


# Windows
cv2.namedWindow("Accident Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Accident Detection", 1280, 720)  # Resized for better viewing

cv2.namedWindow("Vehicle Log", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Vehicle Log", log_width, log_height)
cv2.setMouseCallback("Vehicle Log", mouse_scroll)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, conf=0.25, persist=True, tracker=r"bytetrack.yaml")

    if results[0].boxes.id is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            track_id = int(box.id.item())
            cls = int(box.cls.item())
            label_name = model.names[cls]

            # Initialize new track
            if track_id not in track_history:
                track_history[track_id] = {
                    "labels": ["car_normal"],  # Start with a default state
                    "color": (0, 255, 0),  # Green for normal
                }

            # Update accident state
            if label_name in accident_classes:
                if track_history[track_id]["labels"][-1] != label_name:
                    track_history[track_id]["labels"].append(label_name)
                track_history[track_id]["color"] = (0, 0, 255)  # Red for accident

            display_label = track_history[track_id]["labels"][-1]
            color = track_history[track_id]["color"]

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"ID {track_id} | {display_label}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

    # --- Create scrollable log ---
    log_img = 255 * np.ones((log_height, log_width, 3), dtype=np.uint8)
    y_offset = 30
    cv2.putText(
        log_img,
        "Vehicle Log",
        (10, y_offset),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2,
    )

    all_lines = []
    for vid, vdata in track_history.items():
        history_str = " - ".join(vdata["labels"])
        all_lines.append(f"ID {vid}: {history_str}")

    total_lines = len(all_lines)
    start_idx = max(0, scroll_offset)
    end_idx = min(start_idx + lines_per_page, total_lines)
    visible_lines = all_lines[start_idx:end_idx]

    for line in visible_lines:
        y_offset += 25
        cv2.putText(
            log_img, line, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
        )

    # --- Draw scrollbar ---
    if total_lines > lines_per_page:
        bar_height = int((lines_per_page / total_lines) * (log_height - 40))
        bar_y = (
            int(
                (scroll_offset / (total_lines - lines_per_page))
                * (log_height - 40 - bar_height)
            )
            + 20
        )
        cv2.rectangle(
            log_img,
            (log_width - 15, 20),
            (log_width - 5, log_height - 20),
            (200, 200, 200),
            -1,
        )  # scrollbar track
        cv2.rectangle(
            log_img,
            (log_width - 15, bar_y),
            (log_width - 5, bar_y + bar_height),
            (100, 100, 100),
            -1,
        )  # scrollbar thumb

    out.write(frame)
    cv2.imshow("Accident Detection", frame)
    cv2.imshow("Vehicle Log", log_img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# --- Save log file ---
with open(log_path, "w") as f:
    for vid, vdata in track_history.items():
        history_str = " -> ".join(vdata["labels"])
        f.write(f"ID {vid}: {history_str}\n")

print(f"✅ Video saved at {output_path}")
print(f"✅ Log saved at {log_path}")
