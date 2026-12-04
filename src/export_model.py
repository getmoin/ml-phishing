"""Export the current champion model and its threshold into the serve/ folder."""
import json
import os

os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
import mlflow
import mlflow.xgboost
from mlflow.tracking import MlflowClient

MODEL_NAME = "phishing-detector"

client = MlflowClient()
champion = client.get_model_version_by_alias(MODEL_NAME, "champion")

# Load the champion from the registry by alias, then save it as a plain XGBoost file.
# Why: the serving container then only needs xgboost, not all of MLflow (smaller image).
model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@champion")
model.save_model("serve/model.json")

# The decision threshold belongs to the model version, so it travels with it
threshold = mlflow.artifacts.load_dict(f"runs:/{champion.run_id}/threshold.json")
with open("serve/threshold.json", "w") as f:
    json.dump(threshold, f)

with open("serve/model_version.txt", "w") as f:
    f.write(str(champion.version))

print(f"Exported champion version {champion.version} "
      f"(threshold {threshold['threshold']:.3f}) to serve/")
