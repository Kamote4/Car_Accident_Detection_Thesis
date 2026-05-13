import os
from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()
# Roboflow API setup
print("loading Roboflow workspace...")
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
print("loading Roboflow project...")
project = rf.workspace("my-workspace-mt1tb").project("accident-detection-model-odyle")

# Dataset root
DATASET_ROOT = r"D:\Thesis Project\dataset\positive_images"


def safe_sort_key(x):
    """Sort numbers before strings. Always return tuple (is_string, value)."""
    try:
        return (0, int(x))  # numeric first
    except ValueError:
        return (1, x)  # then strings


# Loop through each folder (1, 2, 3, ..., "1.1", etc.)
for folder_name in sorted(os.listdir(DATASET_ROOT), key=safe_sort_key):
    folder_path = os.path.join(DATASET_ROOT, folder_name)

    if not os.path.isdir(folder_path):
        continue

    print(
        f"\n📂 Uploading images from folder '{folder_name}' as batch '{folder_name}'..."
    )

    # Upload each image in this folder
    image_files = sorted(os.listdir(folder_path))
    total = len(image_files)

    for i, image_name in enumerate(image_files, start=1):
        image_path = os.path.join(folder_path, image_name)

        if not os.path.isfile(image_path):
            continue

        try:
            project.upload(image_path, batch_name=folder_name)
            print(f"✅ [{i}/{total}] Uploaded: {image_name}")
        except Exception as e:
            print(f"❌ Failed to upload {image_name}: {e}")
