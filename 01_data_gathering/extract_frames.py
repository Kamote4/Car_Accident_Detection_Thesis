import cv2
import os

# === CONFIGURATION ===
VIDEO_DIR = "videos"  # Folder where videos are stored
OUTPUT_DIR = "dataset/images"  # folder for all extracted images
FRAME_INTERVAL = 5  # Save 1 frame every N frames
IMAGE_FORMAT = "jpg"

# === CREATE OUTPUT FOLDER IF NOT EXISTS ===
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === GLOBAL COUNTERS ===
total_images = 0
total_duration = 0.0  # in seconds


def extract_frames_from_video(video_path, output_folder, frame_interval):
    global total_images, total_duration

    # Get video name without extension
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_seconds = frame_count / fps if fps > 0 else 0
    duration_minutes = duration_seconds / 60
    total_duration += duration_seconds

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
            total_images += 1

        current_frame += 1

    cap.release()

    # Print per-video summary
    print(f"\n🎥 Video: {video_name}")
    print(f"   • FPS: {fps:.2f}")
    print(f"   • Duration: {duration_seconds:.2f} sec ({duration_minutes:.2f} min)")
    print(f"   • Total Frames: {frame_count}")
    print(f"   • Extracted Images: {saved_count}")


def process_all_videos(video_dir, output_dir, frame_interval):
    for file in os.listdir(video_dir):
        if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".wmv")):
            video_path = os.path.join(video_dir, file)
            extract_frames_from_video(video_path, output_dir, frame_interval)


if __name__ == "__main__":
    process_all_videos(VIDEO_DIR, OUTPUT_DIR, FRAME_INTERVAL)

    # Print final summary
    print("\n" + "=" * 50)
    print("📊 FINAL DATASET SUMMARY")
    print(f"   • Total Images: {total_images}")
    print(
        f"   • Total Video Duration: {total_duration:.2f} sec ({total_duration / 60:.2f} min)"
    )
    print("=" * 50)
