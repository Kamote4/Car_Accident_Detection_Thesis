from ultralytics import YOLO

if __name__ == "__main__":
    # Load a pretrained YOLOv7 model. Make sure 'yolov7.pt' is in your directory.
    model = YOLO("yolov7.pt")

    # --- Training Configuration ---
    # Dataset: Accident-detection-model-13/data.yaml
    # Epochs: 100
    # Image Size: 640x640
    # Batch Size: 16
    # Device: 0, GPU
    # Name: yolov7_binary_v2

    results = model.train(
        data="Accident-detection-model-13/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        name="yolov7_binary_v2",
    )

    print("--- Training Complete ---")
    print(f"Results saved to the 'runs/detect/yolov7_binary_v2' directory.")
