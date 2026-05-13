import os
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient

load_dotenv()
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com", api_key=os.environ["ROBOFLOW_API_KEY"]
)

result = client.run_workflow(
    workspace_name="my-workspace-mt1tb",
    workflow_id="find-cars-collisions-head-on-collisions-side-collisions-and-roll-overs",
    images={"image": "YOUR_IMAGE.jpg"},
    use_cache=True,  # cache workflow definition for 15 minutes
)
