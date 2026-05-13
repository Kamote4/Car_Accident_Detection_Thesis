import os
from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()
# Initialize Roboflow
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
project = rf.workspace("my-workspace-mt1tb").project("accident-detection-model-odyle")

# Positive dataset path
POSITIVE_ROOT = "dataset/positive_images"

# Upload each folder (1, 2, …, 53) as its own batch
for folder_name in sorted(os.listdir(POSITIVE_ROOT)):
    folder_path = os.path.join(POSITIVE_ROOT, folder_name)

    if os.path.isdir(folder_path):
        print(
            f"📤 Uploading positive images from folder: {folder_name} (batch {folder_name})"
        )

        for file_name in os.listdir(folder_path):
            if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                file_path = os.path.join(folder_path, file_name)
                project.upload(file_path, batch_name=folder_name)  # batch = folder name
                print(f"   ✅ Uploaded: {file_path}")

print("🎉 All positive images uploaded with matching batch names.")
