from ultralytics import YOLO


def train_model():
    """
    Loads a pretrained YOLOv8 model and trains it on the custom dataset.
    """
    # Load a pretrained YOLOv8n model
    model = YOLO("yolov8n.pt")

    # Train the model on the custom dataset
    print("--- Starting YOLOv8 Training ---")
    results = model.train(
        data="custom_dataset/custom_dataset.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        name="yolov8n_custom_training",
    )
    print("--- Training Complete ---")
    print(f"Results saved to: {results.save_dir}")


if __name__ == "__main__":
    train_model()
