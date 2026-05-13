# Project Methodology: Accident Detection and Tracking

This document outlines the methodology used in the accident detection and tracking project. The project leverages the YOLOv8 object detection model and the ByteTrack tracking algorithm to identify and track vehicles involved in accidents.

## 1. Project Dependencies

The project relies on a number of Python libraries, as specified in `requirements.txt`. Key dependencies include:

- **ultralytics**: For the YOLOv8 model implementation.
- **opencv-python**: For video processing and visualization.
- **torch**: The underlying deep learning framework for YOLOv8.
- **numpy**: For numerical operations.

## 2. Dataset and Model Training

### 2.1. Dataset

The project utilizes a custom dataset located in the `Accident-detection-model-11` directory. This dataset is pre-configured with a `data.yaml` file, which specifies the paths to the training, validation, and test sets, as well as the class names. The dataset includes various accident types, such as `car_headon`, `car_side`, `car_rearend`, and `car_rollover`.

### 2.2. Model Training

The training process is handled by the `train_yolov8_v3.py` script. The key training parameters are as follows:

- **Model**: `yolov8m.pt` (a medium-sized pretrained YOLOv8 model).
- **Epochs**: 100
- **Image Size**: 640x640
- **Batch Size**: 16
- **Device**: GPU (device 0)
- **Output Directory**: `runs/detect/yolov8m_v3`

The script loads the pretrained model and fine-tunes it on the custom accident dataset. The trained model weights are saved to the output directory.

## 3. Accident Detection and Tracking

The core logic for accident detection and tracking is implemented in `model_test_byte_new.py`. This script processes a video file, performs object detection and tracking, and generates an output video with visualizations and a log file.

### 3.1. Video Processing

The script takes an input video from the `Videos for testing` directory and generates an output video in the `Video output` directory. It uses OpenCV to read and write video frames.

### 3.2. Object Detection and Tracking

The script uses the fine-tuned YOLOv8 model to detect objects in each frame of the video. The `model.track()` function is used to perform both detection and tracking. The tracking is configured using the `bytetrack.yaml` file, which specifies the parameters for the ByteTrack algorithm.

Key ByteTrack parameters include:

- **`track_high_thresh`**: 0.65
- **`track_low_thresh`**: 0.4
- **`new_track_thresh`**: 0.908
- **`track_buffer`**: 300
- **`match_thresh`**: 0.5

### 3.3. State Management and Visualization

The script maintains a history of each tracked vehicle, including its state (e.g., "car_normal", "car_headon"). The state is updated based on the detection results. The color of the bounding box changes to red when an accident is detected.

A separate window displays a scrollable log of all tracked vehicles and their state history. This provides a real-time overview of the tracking process.

## 4. Output and Logging

The script generates two main outputs:

1.  **Annotated Video**: An MP4 video file with bounding boxes and labels drawn on the frames.
2.  **Log File**: A text file that records the state history of each tracked vehicle.

These outputs are saved to the `Video output` and `saved logs` directories, respectively.
