import cv2
import os
from datetime import datetime

# === CONFIGURATION ===
NEGATIVE_VIDEO_DIR = "Negative_Videos"  # Folder containing non-collision videos
POSITIVE_VIDEO_DIR = "Positive_Videos"  # Folder containing collision videos
OUTPUT_DIR = "dataset"  # Root dataset folder
FRAME_INTERVAL = 5  # Save 1 frame every N frames
IMAGE_FORMAT = "jpg"  # Change to "png" if needed

# Output image folders
NEGATIVE_IMG_DIR = os.path.join(OUTPUT_DIR, "negative_images")
POSITIVE_IMG_DIR = os.path.join(OUTPUT_DIR, "positive_images")
os.makedirs(NEGATIVE_IMG_DIR, exist_ok=True)
os.makedirs(POSITIVE_IMG_DIR, exist_ok=True)

# Result text files
NEGATIVE_RESULT_FILE = "Negative scenes frames result.txt"
POSITIVE_RESULT_FILE = "Positive scenes frames result.txt"
FINAL_SUMMARY_FILE = "Final Dataset Summary.txt"

# === GLOBAL COUNTERS ===
total_negative_images = 0
total_positive_images = 0
total_negative_duration = 0.0
total_positive_duration = 0.0


def log_result(result_file, content):
    """Append logs to the result text file."""
    with open(result_file, "a", encoding="utf-8") as f:
        f.write(content + "\n")


def extract_frames_from_video(
    video_path, output_folder, frame_interval, result_file, is_positive=False
):
    global total_negative_images, total_positive_images
    global total_negative_duration, total_positive_duration

    # Get video name without extension
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # Open video file
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_seconds = frame_count / fps if fps > 0 else 0
    duration_minutes = duration_seconds / 60

    if is_positive:
        total_positive_duration += duration_seconds
    else:
        total_negative_duration += duration_seconds

    saved_count = 0
    current_frame = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # End of video

        # Save only every Nth frame
        if current_frame % frame_interval == 0:
            image_name = f"{video_name}_frame_{saved_count:05d}.{IMAGE_FORMAT}"
            image_path = os.path.join(output_folder, image_name)
            cv2.imwrite(image_path, frame)
            saved_count += 1

            if is_positive:
                total_positive_images += 1
            else:
                total_negative_images += 1

        current_frame += 1

    cap.release()

    # Prepare log content
    log_text = (
        f"🎥 Video: {video_name}\n"
        f"   • FPS: {fps:.2f}\n"
        f"   • Duration: {duration_seconds:.2f} sec ({duration_minutes:.2f} min)\n"
        f"   • Total Frames: {frame_count}\n"
        f"   • Extracted Images: {saved_count}\n" + "-" * 40
    )

    # Print to console
    print(log_text)

    # Save to result file
    log_result(result_file, log_text)


def process_all_videos(
    video_dir, output_dir, frame_interval, result_file, is_positive=False
):
    # Reset the log file first
    with open(result_file, "w", encoding="utf-8") as f:
        f.write(f"=== {'POSITIVE' if is_positive else 'NEGATIVE'} VIDEO RESULTS ===\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    for file in os.listdir(video_dir):
        if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".wmv")):
            video_path = os.path.join(video_dir, file)
            extract_frames_from_video(
                video_path, output_dir, frame_interval, result_file, is_positive
            )


def append_final_summary(result_file, total_images, total_duration, label):
    """Append final summary stats to the result file."""
    summary = (
        "\n" + "=" * 60 + "\n"
        f"📊 FINAL {label.upper()} DATASET SUMMARY\n"
        f"   • Total {label} Images: {total_images}\n"
        f"   • Total {label} Video Duration: {total_duration:.2f} sec ({total_duration / 60:.2f} min)\n"
        + "=" * 60
        + "\n"
    )
    log_result(result_file, summary)


def create_final_dataset_summary():
    """Create a master summary file for the entire dataset."""
    total_images = total_negative_images + total_positive_images
    total_duration = total_negative_duration + total_positive_duration

    summary = (
        "=== FINAL DATASET SUMMARY ===\n"
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        + "="
        * 60
        + "\n"
        f"📊 FINAL DATASET SUMMARY\n"
        f"   • Total Negative Images: {total_negative_images}\n"
        f"   • Total Positive Images: {total_positive_images}\n"
        f"   • TOTAL IMAGES: {total_images}\n"
        f"   • Total Negative Video Duration: {total_negative_duration:.2f} sec ({total_negative_duration / 60:.2f} min)\n"
        f"   • Total Positive Video Duration: {total_positive_duration:.2f} sec ({total_positive_duration / 60:.2f} min)\n"
        f"   • TOTAL DURATION: {total_duration:.2f} sec ({total_duration / 60:.2f} min)\n"
        + "=" * 60
        + "\n"
    )

    with open(FINAL_SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write(summary)


if __name__ == "__main__":
    # Process negative videos
    print("\n🔹 Processing Negative Videos...")
    process_all_videos(
        NEGATIVE_VIDEO_DIR,
        NEGATIVE_IMG_DIR,
        FRAME_INTERVAL,
        NEGATIVE_RESULT_FILE,
        is_positive=False,
    )

    # Process positive videos
    print("\n🔸 Processing Positive Videos...")
    process_all_videos(
        POSITIVE_VIDEO_DIR,
        POSITIVE_IMG_DIR,
        FRAME_INTERVAL,
        POSITIVE_RESULT_FILE,
        is_positive=True,
    )

    # Append individual summaries to result files
    append_final_summary(
        NEGATIVE_RESULT_FILE, total_negative_images, total_negative_duration, "Negative"
    )
    append_final_summary(
        POSITIVE_RESULT_FILE, total_positive_images, total_positive_duration, "Positive"
    )

    # Create a final dataset summary file
    create_final_dataset_summary()

    # Final dataset summary for console
    print("\n" + "=" * 60)
    print("📊 FINAL DATASET SUMMARY")
    print(f"   • Total Negative Images: {total_negative_images}")
    print(f"   • Total Positive Images: {total_positive_images}")
    print(f"   • TOTAL IMAGES: {total_negative_images + total_positive_images}")
    print(
        f"   • Total Negative Video Duration: {total_negative_duration:.2f} sec ({total_negative_duration / 60:.2f} min)"
    )
    print(
        f"   • Total Positive Video Duration: {total_positive_duration:.2f} sec ({total_positive_duration / 60:.2f} min)"
    )
    print(
        f"   • TOTAL DURATION: {(total_negative_duration + total_positive_duration):.2f} sec ({(total_negative_duration + total_positive_duration) / 60:.2f} min)"
    )
    print("=" * 60)
