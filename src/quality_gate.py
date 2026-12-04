"""Fail the pipeline if the model just trained is below the minimum quality bar."""
import json
import sys

GATES = {"test_pr_auc": 0.95, "test_recall": 0.90}   # set slightly below your first good run

with open("metrics.json") as f:
    metrics = json.load(f)

failures = {k: round(metrics[k], 4) for k, minimum in GATES.items() if metrics[k] < minimum}
if failures:
    print(f"Quality gate FAILED: {failures} (minimums: {GATES})")
    sys.exit(1)
print(f"Quality gate passed: { {k: round(metrics[k], 4) for k in GATES} }")
