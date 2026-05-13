from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")

    # --- Training Configuration ---
    # Dataset: Accident-detection-model-11/data.yaml
    # Epochs: 100
    # Image Size: 640x640
    # Batch Size: 16
    # Device: 0, GPU
    # Name: where to save the results in a new directory.

    results = model.train(
        data="Accident-detection-model-13\data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        name="yolov8n_binary",
    )

    print("--- Training Complete ---")
    print("Results saved to the 'runs/detect/yolov8n_binary' directory.")
