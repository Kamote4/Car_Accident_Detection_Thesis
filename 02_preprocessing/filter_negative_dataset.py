import os
import yaml
from collections import defaultdict


def filter_negative_dataset(dataset_dir, output_file, analysis_output_file):
    """
    Filters the negative dataset based on instance count and bounding box size,
    with an exception for files containing 'negative' in their name.
    """
    print(f"Starting analysis of negative dataset at: {dataset_dir}")

    # --- Configuration ---
    MAX_INSTANCES_PER_IMAGE = 4
    MIN_BBOX_AREA = 0.002  # Normalized area (width * height)
    PRESERVE_KEYWORD = "negative"  # Case-insensitive

    # --- Data Loading ---
    data_yaml_path = os.path.join(dataset_dir, "data.yaml")
    with open(data_yaml_path, "r") as f:
        data = yaml.safe_load(f)
    class_names = data["names"]

    # --- Analysis ---
    selected_images = set()
    final_instance_count = 0
    preserved_image_count = 0

    for split in ["train", "valid", "test"]:
        labels_dir = os.path.join(dataset_dir, split, "labels")
        images_dir = os.path.join(dataset_dir, split, "images")
        if not os.path.exists(labels_dir):
            continue

        for label_file in os.listdir(labels_dir):
            label_path = os.path.join(labels_dir, label_file)

            with open(label_path, "r") as f:
                lines = [line.strip() for line in f if line.strip()]

            # --- Exception Rule ---
            is_preserved = PRESERVE_KEYWORD in label_file.lower()

            # --- Filtering Logic ---
            passes_filters = True
            # 1. Filter by max instances per image (if not preserved)
            if not is_preserved and len(lines) > MAX_INSTANCES_PER_IMAGE:
                passes_filters = False

            # 2. Filter by minimum bounding box area
            valid_instances_in_image = 0
            for line in lines:
                parts = line.split()
                w = float(parts[3])
                h = float(parts[4])
                area = w * h
                # Only apply area filter if the image is not preserved
                if is_preserved or area >= MIN_BBOX_AREA:
                    valid_instances_in_image += 1

            if valid_instances_in_image == 0:
                passes_filters = False

            # --- Selection ---
            if passes_filters or is_preserved:
                base_name = os.path.splitext(label_file)[0]
                image_found = False
                for ext in [".jpg", ".jpeg", ".png"]:
                    image_path = os.path.join(images_dir, base_name + ext)
                    if os.path.exists(image_path):
                        selected_images.add(image_path)
                        image_found = True
                        break

                if image_found:
                    final_instance_count += valid_instances_in_image
                    if is_preserved:
                        preserved_image_count += 1

    # --- Reporting ---
    report_lines = []
    report_lines.append("--- Filtered Negative Dataset Analysis ---\n")
    report_lines.append(f"Filters Applied:")
    report_lines.append(f"  - Max Instances per Image: {MAX_INSTANCES_PER_IMAGE}")
    report_lines.append(f"  - Min Bounding Box Area: {MIN_BBOX_AREA} (normalized)")
    report_lines.append(
        f"  - Preservation Keyword: '{PRESERVE_KEYWORD}' (case-insensitive)\n"
    )
    report_lines.append("--- Results ---\n")
    report_lines.append(f"Total number of selected images: {len(selected_images)}")
    report_lines.append(f"  - Images preserved by keyword: {preserved_image_count}")
    report_lines.append(
        f"Total number of selected 'car_normal' instances: {final_instance_count}\n"
    )

    report_content = "\n".join(report_lines)
    print(report_content)

    # Save the analysis report
    with open(analysis_output_file, "w") as f:
        f.write(report_content)
    print(f"Analysis report saved to {analysis_output_file}")

    # Save the list of selected image file paths
    with open(output_file, "w") as f:
        for image_path in sorted(list(selected_images)):
            f.write(f"{image_path}\n")
    print(f"List of selected image files saved to {output_file}")


if __name__ == "__main__":
    filter_negative_dataset(
        dataset_dir="Accident-detection-model-10",
        output_file="selected_negative_images.txt",
        analysis_output_file="filtered_negative_analysis.txt",
    )
