from ultralytics import YOLO

if __name__ == "__main__":
    # Load a pretrained YOLOv8n model
    model = YOLO("yolov8n.pt")

    # --- Training Configuration ---
    # Dataset: Using the new dataset with the full negative set.
    # Epochs: 100 (a good starting point for convergence)
    # Image Size: 640x640, a standard for YOLO models.
    # Batch Size: 32, an aggressive value for an 8GB GPU. May cause out-of-memory errors.
    # Device: 0, to ensure the first GPU is used.
    # Name: 'yolov8n_v2', to save the results in a new directory.

    results = model.train(
        data="custom_dataset_v2/custom_dataset.yaml",
        epochs=100,
        imgsz=640,
        batch=32,
        device=0,
        name="yolov8n_v2",
    )

    print("--- Training Complete ---")
    print("Results saved to the 'runs/detect/yolov8n_v2' directory.")
