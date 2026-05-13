import cv2
import os

# === CONFIGURATION ===
# VIDEO_DIR = "videos"  # Folder containing input videos
OUTPUT_DIR = "sample_images"  # Folder to save extracted frames
FRAME_INTERVAL = 5  # Save 1 frame every N frames
IMAGE_FORMAT = "jpg"  # Image format: "jpg" or "png"

# Create output directory if not exists
os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_frames(video_path, output_dir, frame_interval=5, image_format="jpg"):
    """Extract frames from a video and save them as images."""
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: Could not open {video_path}")
        return

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"\n🎥 Processing {video_name} | {frame_count} frames | {fps:.2f} FPS")

    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Save only every Nth frame
        if frame_idx % frame_interval == 0:
            image_name = f"{video_name}_frame_{saved_count:05d}.{image_format}"
            image_path = os.path.join(output_dir, image_name)
            cv2.imwrite(image_path, frame)
            saved_count += 1

        frame_idx += 1

    cap.release()
    print(f"✅ Done: {video_name} | Saved {saved_count} frames")


if __name__ == "__main__":
    # Path to the specific video
    video_to_process = "Philippine_positive_video/3p.mp4"

    # Check if the video file exists
    if os.path.exists(video_to_process):
        extract_frames(video_to_process, OUTPUT_DIR, FRAME_INTERVAL, IMAGE_FORMAT)
        print(f"\n🎉 Frames from {video_to_process} are saved in '{OUTPUT_DIR}'")
    else:
        print(f"❌ Error: Video file not found at {video_to_process}")
