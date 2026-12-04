"""Train, evaluate and register a phishing detector. Run from the project root."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")  # draw charts without a display
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
from mlflow.tracking import MlflowClient
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = "phishing-detector"
POSITIVE_LABEL = "-1"   # confirm in Stage B2 which value of 'Result' means phishing
TARGET_RECALL = 0.95    # security choice: catch at least 95% of phishing sites
SEED = 42               # fixed seed so results are reproducible


def load_data():
    ds = fetch_openml(data_id=4534, as_frame=True)
    X = ds.data.apply(lambda col: col.astype(str).astype(int))   # categories -> integers
    y = (ds.target.astype(str) == POSITIVE_LABEL).astype(int)    # 1 = phishing, 0 = legitimate
    return X, y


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


def promote(run_id, new_pr_auc):
    """Governance: only promote the new version if it beats the current champion."""
    client = MlflowClient()
    version = client.search_model_versions(
        f"name='{MODEL_NAME}' and run_id='{run_id}'")[0].version
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
        champion_pr_auc = client.get_run(champion.run_id).data.metrics.get("test_pr_auc", -1.0)
    except Exception:
        champion_pr_auc = -1.0  # no champion yet
    if new_pr_auc > champion_pr_auc:
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
        print(f"Promoted version {version} to champion "
              f"(PR-AUC {new_pr_auc:.4f} > {champion_pr_auc:.4f})")
    else:
        print(f"Version {version} registered but NOT promoted "
              f"(PR-AUC {new_pr_auc:.4f} <= champion {champion_pr_auc:.4f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    X, y = load_data()
    print(f"Rows: {len(X)}, features: {X.shape[1]}, phishing share: {y.mean():.1%}")

    # 70% train, 15% validation, 15% test, stratified so each split keeps the class balance
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    # Save splits: train is the drift reference, test feeds the load test
    X_train.assign(label=y_train).to_csv("data/train.csv", index=False)
    X_test.assign(label=y_test).to_csv("data/test.csv", index=False)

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
    params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "subsample": 0.8,                 # each tree sees 80% of rows: reduces overfitting
        "colsample_bytree": 0.8,          # each tree sees 80% of features: reduces overfitting
        "scale_pos_weight": float((y_train == 0).sum() / (y_train == 1).sum()),  # class imbalance
        "eval_metric": "aucpr",
        "random_state": SEED,
    }
    with mlflow.start_run(run_name="xgboost") as run:
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # Choose the threshold on VALIDATION data, then report on TEST data (no leakage)
        val_scores = model.predict_proba(X_val)[:, 1]
        threshold = pick_threshold(y_val, val_scores, TARGET_RECALL)
        test_scores = model.predict_proba(X_test)[:, 1]
        val_metrics = evaluate(y_val, val_scores, threshold)
        test_metrics = evaluate(y_test, test_scores, threshold)
        cm = confusion_matrix(y_test, (test_scores >= threshold).astype(int))

        mlflow.log_params(params)
        mlflow.log_params({"threshold": round(threshold, 4), "target_recall": TARGET_RECALL})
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

        # Log the model and register it as a new version in the model registry
        mlflow.xgboost.log_model(model, artifact_path="model",
                                 input_example=X_train.head(2),
                                 registered_model_name=MODEL_NAME)

        print("XGBoost (test):", {k: round(v, 4) for k, v in test_metrics.items()},
              "| threshold:", round(threshold, 3))
        print("Confusion matrix [[TN, FP], [FN, TP]]:", cm.tolist())

    with open("metrics.json", "w") as f:
        json.dump({f"test_{k}": v for k, v in test_metrics.items()}, f, indent=2)

    promote(run.info.run_id, test_metrics["pr_auc"])


if __name__ == "__main__":
    main()
