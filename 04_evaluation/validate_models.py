from ultralytics import YOLO
import os


def validate_model(model_path, data_config, model_name):
    """
    Validates a YOLOv8 model and saves the results to a text file.

    Args:
        model_path (str): Path to the trained model weights (.pt file).
        data_config (str): Path to the data configuration file (.yaml file).
        model_name (str): Name for the validation run.
    """
    if not os.path.exists(model_path):
        print(f"Model weights not found at: {model_path}")
        return

    print(f"--- Validating {model_name} ---")
    try:
        model = YOLO(model_path)
        results = model.val(
            data=data_config,
            imgsz=640,
            batch=16,
            device=0,
            name=f"{model_name}_validation",
        )

        # Get the summary dictionary from the results object
        summary_dict = results.summary()

        # Print the keys of the first dictionary in the list to see what's available
        if summary_dict:
            print("Available keys in summary dictionary:", summary_dict[0].keys())

        # Fallback to a simpler summary if the keys are not as expected
        summary = "Could not generate table. Please see console output for results."
        try:
            header = f"{'Class':<20} {'Images':>10} {'Instances':>10} {'Box(P)':>10} {'R':>10} {'mAP50':>10} {'mAP50-95':>10}"
            divider = "-" * len(header)

            class_rows = []
            for item in summary_dict:
                class_rows.append(
                    f"{item['name']:<20} {item['images']:>10} {item['instances']:>10} {item['metrics/precision(B)']:>10.4f} {item['metrics/recall(B)']:>10.4f} {item['metrics/mAP50(B)']:>10.4f} {item['metrics/mAP50-95(B)']:>10.4f}"
                )

            summary = f"Validation summary for {model_name}:\n\n"
            summary += f"{header}\n{divider}\n"
            summary += "\n".join(class_rows)

            summary += "\n\nSpeed:\n"
            summary += f"  Pre-process: {results.speed['preprocess']:.2f}ms\n"
            summary += f"  Inference: {results.speed['inference']:.2f}ms\n"
            summary += f"  Post-process: {results.speed['postprocess']:.2f}ms\n"
        except KeyError as e:
            print(
                f"A KeyError occurred: {e}. The summary dictionary has unexpected keys."
            )

        # Save to file in the correct, newly created validation directory
        output_path = os.path.join(results.save_dir, "validation_results.txt")

        with open(output_path, "w") as f:
            f.write(summary)

        print(f"--- Validation for {model_name} Complete ---")
        print(f"Results saved to the '{results.save_dir}' directory.")
        print(f"Summary saved to {output_path}")

    except Exception as e:
        print(f"An error occurred during validation of {model_name}: {e}")


if __name__ == "__main__":
    data_yaml_path = "Accident-detection-model-11/data.yaml"

    models_to_validate = {
        "yolov8n_v3": "runs/detect/yolov8n_v3/weights/best.pt"  # ,
        # "yolov8s_v3": "runs/detect/yolov8s_v3/weights/best.pt",
        # "yolov8m_v3": "runs/detect/yolov8m_v3/weights/best.pt",
    }

    for name, path in models_to_validate.items():
        validate_model(path, data_yaml_path, name)
