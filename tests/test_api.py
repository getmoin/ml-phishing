import os
import sys

# The app loads model files relative to the serve/ folder
SERVE_DIR = os.path.join(os.path.dirname(__file__), "..", "serve")
os.chdir(SERVE_DIR)
sys.path.insert(0, os.getcwd())

from fastapi.testclient import TestClient  # noqa: E402
from app import app, FEATURES              # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability():
    r = client.post("/predict", json={"features": {f: 1 for f in FEATURES}})
    assert r.status_code == 200
    assert 0.0 <= r.json()["score"] <= 1.0


def test_missing_features_rejected():
    r = client.post("/predict", json={"features": {}})
    assert r.status_code == 422
