import os
from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
project = rf.workspace("my-workspace-mt1tb").project("accident-detection-model-odyle")
version = project.version(11)
dataset = version.download("yolov8")
