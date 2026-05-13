import os
from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
project = rf.workspace("my-workspace-mt1tb").project("accident-detection-model-odyle")
version = project.version(8)
dataset = version.download("yolov8")
print(f"Dataset downloaded to: {dataset.location}")
