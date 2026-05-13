import os
import yaml
from collections import defaultdict
import argparse


def analyze_dataset(dataset_dir, output_file):
    """
    Analyzes the dataset to count total instances and unique images per class.
    Saves the analysis to a text file.
    """
    data_yaml_path = os.path.join(dataset_dir, "data.yaml")
    with open(data_yaml_path, "r") as f:
        data = yaml.safe_load(f)

    class_names = data["names"]
    # Ensure all expected classes are present, even if not in the YAML
    all_class_names = (
        class_names + ["car_normal"] if "car_normal" not in class_names else class_names
    )

    instance_counts = defaultdict(int)
    image_counts = defaultdict(set)
    total_image_files = set()

    for split in ["train", "valid", "test"]:
        labels_dir = os.path.join(dataset_dir, split, "labels")
        if not os.path.exists(labels_dir):
            continue

        for label_file in os.listdir(labels_dir):
            image_name = os.path.splitext(label_file)[0]
            total_image_files.add(image_name)

            with open(os.path.join(labels_dir, label_file), "r") as f:
                lines = f.readlines()

            # Track unique classes within this single file
            classes_in_this_file = set()
            for line in lines:
                if not line.strip():
                    continue

                class_id = int(line.split()[0])
                class_name = class_names[class_id]

                # Count every instance
                instance_counts[class_name] += 1
                classes_in_this_file.add(class_name)

            # For each unique class in the file, add the image name to the set
            for class_name in classes_in_this_file:
                image_counts[class_name].add(image_name)

    # Prepare the report
    report_lines = []
    report_lines.append(
        f"Total number of unique images in the dataset: {len(total_image_files)}\n"
    )
    report_lines.append("--- Dataset Analysis ---\n")

    total_positive_instances = 0
    for name in all_class_names:
        num_instances = instance_counts[name]
        num_images = len(image_counts[name])

        if name != "car_normal":
            total_positive_instances += num_instances

        report_lines.append(f"Class: {name}")
        report_lines.append(f"  - Total Instances (Bounding Boxes): {num_instances}")
        report_lines.append(f"  - Number of Unique Images: {num_images}\n")

    report_lines.append("--- Summary ---\n")
    report_lines.append(
        f"Total Positive (Accident) Instances: {total_positive_instances}"
    )

    report_content = "\n".join(report_lines)

    # Print to console and save to file
    print(report_content)
    with open(output_file, "w") as f:
        f.write(report_content)
    print(f"\nAnalysis has been saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a YOLO dataset.")
    parser.add_argument("dataset_dir", type=str, help="Path to the dataset directory.")
    parser.add_argument(
        "output_file", type=str, help="Path to the output analysis file."
    )
    args = parser.parse_args()

    analyze_dataset(args.dataset_dir, args.output_file)
