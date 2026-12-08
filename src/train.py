"""Stage 3 - TRAIN: fit a baseline and XGBoost, pick the threshold, log everything to MLflow.

Reads data/train.csv, data/val.csv, data/test.csv (made by the preprocess stage).
Writes metrics.json (test metrics) and reports/train.json (which MLflow run to register).
Registering and promoting the model is the next stage: src/register.py.
Run from the project root. CLI flags override params.yaml for quick ad-hoc experiments.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")  # draw charts without a display
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from xgboost import XGBClassifier

from params import load_params

os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def load_split(name):
    df = pd.read_csv(f"data/{name}.csv")
    return df.drop(columns=["label"]), df["label"]


def pick_threshold(y_true, scores, target_recall):
    """Among thresholds that reach the target recall, pick the one with the best precision."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    ok = np.where(recall[:-1] >= target_recall)[0]
    best = ok[np.argmax(precision[ok])]
    return float(thresholds[best])


def evaluate(y_true, scores, threshold):
    preds = (scores >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision": float(precision_score(y_true, preds)),
        "recall": float(recall_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds)),
    }


def main():
    params = load_params()
    cfg, seed = params["train"], params["seed"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-depth", type=int, default=cfg["max_depth"])
    parser.add_argument("--n-estimators", type=int, default=cfg["n_estimators"])
    parser.add_argument("--learning-rate", type=float, default=cfg["learning_rate"])
    args = parser.parse_args()

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    print(f"Train {len(X_train)} | validation {len(X_val)} | test {len(X_test)} rows")

    mlflow.set_experiment("phishing-detection")

    # 1) Baseline: always start simple, so you know what "better" means
    with mlflow.start_run(run_name="baseline-logreg"):
        base = LogisticRegression(max_iter=1000)
        base.fit(X_train, y_train)
        base_metrics = evaluate(y_val, base.predict_proba(X_val)[:, 1], 0.5)
        mlflow.log_params({"model": "logistic_regression", "max_iter": 1000})
        mlflow.log_metrics({f"val_{k}": v for k, v in base_metrics.items()})
        print("Baseline (validation):", {k: round(v, 4) for k, v in base_metrics.items()})

    # 2) Main model: XGBoost
    xgb_params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "subsample": cfg["subsample"],
        "colsample_bytree": cfg["colsample_bytree"],
        "scale_pos_weight": float((y_train == 0).sum() / (y_train == 1).sum()),  # class imbalance
        "eval_metric": "aucpr",
        "random_state": seed,
    }
    with mlflow.start_run(run_name="xgboost") as run:
        model = XGBClassifier(**xgb_params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # Choose the threshold on VALIDATION data, then report on TEST data (no leakage)
        val_scores = model.predict_proba(X_val)[:, 1]
        threshold = pick_threshold(y_val, val_scores, cfg["target_recall"])
        test_scores = model.predict_proba(X_test)[:, 1]
        val_metrics = evaluate(y_val, val_scores, threshold)
        test_metrics = evaluate(y_test, test_scores, threshold)
        cm = confusion_matrix(y_test, (test_scores >= threshold).astype(int))

        mlflow.log_params(xgb_params)
        mlflow.log_params({"threshold": round(threshold, 4),
                           "target_recall": cfg["target_recall"]})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_dict({"threshold": threshold}, "threshold.json")
        mlflow.log_dict({"confusion_matrix": cm.tolist(),
                         "order": "[[TN, FP], [FN, TP]]"}, "confusion_matrix.json")

        p, r, _ = precision_recall_curve(y_test, test_scores)
        fig, ax = plt.subplots()
        ax.plot(r, p)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-recall curve (test set)")
        mlflow.log_figure(fig, "pr_curve.png")

        # Log the model with the run. Registering it as a version is the next stage.
        mlflow.xgboost.log_model(model, artifact_path="model", input_example=X_train.head(2))

        print("XGBoost (test):", {k: round(v, 4) for k, v in test_metrics.items()},
              "| threshold:", round(threshold, 3))
        print("Confusion matrix [[TN, FP], [FN, TP]]:", cm.tolist())

    os.makedirs("reports", exist_ok=True)
    with open("metrics.json", "w") as f:
        json.dump({f"test_{k}": v for k, v in test_metrics.items()}, f, indent=2)
    with open("reports/train.json", "w") as f:
        json.dump({"run_id": run.info.run_id, "threshold": threshold}, f, indent=2)


if __name__ == "__main__":
    main()
