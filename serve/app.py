"""Prediction API for the phishing detector, with Prometheus metrics."""
import json
import time

import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel
from xgboost import XGBClassifier

# Load the model once at startup, not on every request (latency)
model = XGBClassifier()
model.load_model("model.json")
FEATURES = model.get_booster().feature_names   # the exact column order the model expects
with open("threshold.json") as f:
    THRESHOLD = json.load(f)["threshold"]
with open("model_version.txt") as f:
    VERSION = f.read().strip()

# Metrics: infrastructure (requests, latency) AND model behavior (labels, score distribution)
REQUESTS = Counter("predict_requests_total", "Prediction requests", ["status"])
LATENCY = Histogram("predict_latency_seconds", "Prediction latency in seconds",
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0))
PREDICTIONS = Counter("predictions_total", "Predictions by label", ["label"])
SCORES = Histogram("prediction_score", "Predicted phishing probability",
                   buckets=[i / 10 for i in range(1, 11)])
MODEL_INFO = Gauge("model_info", "Model version currently served", ["version"])
MODEL_INFO.labels(version=VERSION).set(1)

app = FastAPI(title="Phishing detector")
app.mount("/metrics", make_asgi_app())   # Prometheus scrapes this


class PredictRequest(BaseModel):
    features: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "model_version": VERSION}


@app.post("/predict")
def predict(req: PredictRequest):
    start = time.perf_counter()
    missing = [f for f in FEATURES if f not in req.features]
    if missing:
        REQUESTS.labels(status="error").inc()
        raise HTTPException(status_code=422, detail=f"Missing features: {missing[:5]}")
    row = pd.DataFrame([[req.features[f] for f in FEATURES]], columns=FEATURES)
    score = float(model.predict_proba(row)[0, 1])
    label = "phishing" if score >= THRESHOLD else "legitimate"
    PREDICTIONS.labels(label=label).inc()
    SCORES.observe(score)
    REQUESTS.labels(status="ok").inc()
    LATENCY.observe(time.perf_counter() - start)
    return {"score": score, "label": label, "threshold": THRESHOLD,
            "model_version": VERSION}
