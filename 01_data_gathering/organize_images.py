import os
import shutil

# === CONFIGURATION ===
INPUT_DIR = "dataset/positive_images"  # Folder containing all extracted images
OUTPUT_DIR = "dataset"  # Folder where organized folders will be created
IMAGE_EXTENSIONS = (".jpg", ".png", ".jpeg")

# === CREATE OUTPUT FOLDER IF NOT EXISTS ===
os.makedirs(OUTPUT_DIR, exist_ok=True)


def organize_images():
    for file in os.listdir(INPUT_DIR):
        if file.lower().endswith(IMAGE_EXTENSIONS):
            # Extract video number from filename (before "_frame_")
            video_number = file.split("_frame_")[0]

            # Create a folder for that video
            video_folder = os.path.join(OUTPUT_DIR, video_number)
            os.makedirs(video_folder, exist_ok=True)

            # Move the image into its folder
            src_path = os.path.join(INPUT_DIR, file)
            dst_path = os.path.join(video_folder, file)

            shutil.move(src_path, dst_path)

    print("✅ Images organized successfully!")


if __name__ == "__main__":
    organize_images()
