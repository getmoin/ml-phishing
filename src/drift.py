"""Detect data drift with the Population Stability Index (PSI) and show its effect on predictions."""
import json
import os

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

reference = pd.read_csv("data/train.csv").drop(columns=["label"])   # what the model learned from
current = pd.read_csv("data/test.csv").drop(columns=["label"])      # stand-in for live traffic

model = XGBClassifier()
model.load_model("serve/model.json")
with open("serve/threshold.json") as f:
    THRESHOLD = json.load(f)["threshold"]


def psi(expected, actual):
    """PSI for a categorical feature. Rule of thumb: <0.1 stable, 0.1-0.2 moderate, >0.2 drift."""
    cats = sorted(set(expected.unique()) | set(actual.unique()))
    e = expected.value_counts(normalize=True).reindex(cats, fill_value=0) + 1e-6
    a = actual.value_counts(normalize=True).reindex(cats, fill_value=0) + 1e-6
    return float(((a - e) * np.log(a / e)).sum())


def report(data, title):
    scores = {c: psi(reference[c], data[c]) for c in reference.columns}
    drifted = {c: round(s, 3) for c, s in scores.items() if s > 0.2}
    phishing_share = (model.predict_proba(data[reference.columns])[:, 1] >= THRESHOLD).mean()
    print(f"\n{title}")
    print(f"  max PSI: {max(scores.values()):.3f} | drifted features: {drifted or 'none'}")
    print(f"  share predicted phishing: {phishing_share:.1%}")
    return {"max_psi": round(max(scores.values()), 4), "drifted_features": len(drifted),
            "share_predicted_phishing": round(float(phishing_share), 4)}


results = {"normal": report(current, "Normal traffic (test set vs training data)")}

# Simulate attackers changing tactics: the model's most important feature
# suddenly takes its rarest value on every request
importance = pd.Series(model.feature_importances_, index=reference.columns)
top = importance.idxmax()
rare_value = reference[top].value_counts().idxmin()
shifted = current.copy()
shifted[top] = rare_value
results["simulated"] = report(shifted, f"Simulated drift: '{top}' is now always {rare_value}")
results["simulated"]["shifted_feature"] = top

os.makedirs("reports", exist_ok=True)
with open("reports/drift.json", "w") as f:
    json.dump(results, f, indent=2)
