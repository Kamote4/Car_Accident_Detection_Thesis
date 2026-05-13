import os
import shutil
import yaml


def get_all_files(directory):
    """Returns a set of all file paths in a directory."""
    file_paths = set()
    for root, _, files in os.walk(directory):
        for file in files:
            file_paths.add(os.path.join(root, file))
    return file_paths


def prepare_dataset_v2(positive_dir, negative_dir, output_dir):
    """
    Combines the positive and the full negative datasets into a new structure
    for YOLOv8 training, remapping class IDs as needed.
    """
    print("--- Starting Dataset Preparation (v2) ---")

    # --- Configuration ---
    # Class ID for 'car_normal' in the negative dataset is 0.
    # We will remap it to 4, as positive classes are 0, 1, 2, 3.
    CAR_NORMAL_OLD_ID = 0
    CAR_NORMAL_NEW_ID = 4

    # --- Clean and Create New Directory Structure ---
    if os.path.exists(output_dir):
        print(f"Removing existing directory: {output_dir}")
        shutil.rmtree(output_dir)

    print(f"Creating new directory structure at: {output_dir}")
    for split in ["train", "valid", "test"]:
        os.makedirs(os.path.join(output_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels", split), exist_ok=True)

    # --- 1. Process Positive Dataset ---
    print(f"Processing positive dataset from: {positive_dir}")
    for split in ["train", "valid", "test"]:
        src_img_dir = os.path.join(positive_dir, split, "images")
        src_lbl_dir = os.path.join(positive_dir, split, "labels")

        if not os.path.exists(src_img_dir):
            continue

        for item in os.listdir(src_img_dir):
            shutil.copy(
                os.path.join(src_img_dir, item),
                os.path.join(output_dir, "images", split),
            )
        for item in os.listdir(src_lbl_dir):
            shutil.copy(
                os.path.join(src_lbl_dir, item),
                os.path.join(output_dir, "labels", split),
            )
    print("Positive dataset copied successfully.")

    # --- 2. Process Full Negative Dataset ---
    print(f"Processing full negative dataset from: {negative_dir}")

    all_negative_images = []
    image_extensions = {".jpg", ".jpeg", ".png"}
    for split in ["train", "valid", "test"]:
        img_dir = os.path.join(negative_dir, split, "images")
        if os.path.exists(img_dir):
            for img_file in os.listdir(img_dir):
                if os.path.splitext(img_file)[1].lower() in image_extensions:
                    all_negative_images.append(os.path.join(img_dir, img_file))

    copied_count = 0
    for img_path in all_negative_images:
        # Determine the split ('train', 'valid', 'test') from the path
        path_parts = img_path.split(os.sep)
        if len(path_parts) > 2:
            split = path_parts[-3]  # e.g., .../test/images/file.jpg

            # Copy image
            shutil.copy(img_path, os.path.join(output_dir, "images", split))

            # Find, remap, and copy label
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            label_name = base_name + ".txt"
            src_label_path = os.path.join(negative_dir, split, "labels", label_name)
            dest_label_path = os.path.join(output_dir, "labels", split, label_name)

            if os.path.exists(src_label_path):
                with (
                    open(src_label_path, "r") as f_in,
                    open(dest_label_path, "w") as f_out,
                ):
                    for line in f_in:
                        parts = line.strip().split()
                        class_id = int(parts[0])
                        if class_id == CAR_NORMAL_OLD_ID:
                            f_out.write(f"{CAR_NORMAL_NEW_ID} {' '.join(parts[1:])}\n")
                copied_count += 1

    print(
        f"Full negative dataset copied and remapped successfully. {copied_count} labels processed."
    )
    print("\n--- Dataset Preparation Complete ---")


if __name__ == "__main__":
    # For v2, we create a new output directory to avoid conflicts
    output_dataset_dir = "custom_dataset_v2"

    prepare_dataset_v2(
        positive_dir="Accident-detection-model-8",
        negative_dir="Accident-detection-model-10",
        output_dir=output_dataset_dir,
    )
