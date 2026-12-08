"""Stage 4 - REGISTER: add the trained model to the MLflow registry and promote if it wins.

Reads reports/train.json (the run to register), writes reports/register.json.
Governance rule: the new version becomes `champion` only if its test PR-AUC beats the
current champion. Every candidate is still recorded as a registry version.
Run from the project root.
"""
import json
import os

os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "phishing-detector"


def main():
    with open("reports/train.json") as f:
        run_id = json.load(f)["run_id"]

    client = MlflowClient()
    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME).version
    new_pr_auc = client.get_run(run_id).data.metrics["test_pr_auc"]

    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
        champion_pr_auc = client.get_run(champion.run_id).data.metrics.get("test_pr_auc", -1.0)
    except Exception:
        champion_pr_auc = -1.0  # no champion yet

    promoted = new_pr_auc > champion_pr_auc
    if promoted:
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
        print(f"Promoted version {version} to champion "
              f"(PR-AUC {new_pr_auc:.4f} > {champion_pr_auc:.4f})")
    else:
        print(f"Version {version} registered but NOT promoted "
              f"(PR-AUC {new_pr_auc:.4f} <= champion {champion_pr_auc:.4f})")

    os.makedirs("reports", exist_ok=True)
    with open("reports/register.json", "w") as f:
        json.dump({"model": MODEL_NAME, "version": int(version), "promoted": promoted,
                   "new_pr_auc": new_pr_auc, "champion_pr_auc": champion_pr_auc}, f, indent=2)


if __name__ == "__main__":
    main()
