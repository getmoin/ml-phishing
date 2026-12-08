"""Fail the pipeline if the model just trained is below the minimum quality bar."""
import json
import os
import sys

from params import load_params

GATES = load_params()["quality_gate"]   # minimums live in params.yaml

with open("metrics.json") as f:
    metrics = json.load(f)

failures = {k: round(metrics[k], 4) for k, minimum in GATES.items() if metrics[k] < minimum}

os.makedirs("reports", exist_ok=True)
with open("reports/quality_gate.json", "w") as f:
    json.dump({"passed": not failures, "metrics": {k: metrics[k] for k in GATES},
               "minimums": GATES, "failures": failures}, f, indent=2)

if failures:
    print(f"Quality gate FAILED: {failures} (minimums: {GATES})")
    sys.exit(1)
print(f"Quality gate passed: { {k: round(metrics[k], 4) for k in GATES} }")
