# Phishing detector: an end-to-end MLOps project

Train, track, register, serve, monitor, load-test and drift-check a phishing website classifier, all locally.

- Training and evaluation: `src/train.py` (scikit-learn, XGBoost, MLflow)
- Model registry and promotion gate: MLflow registry, `champion` alias
- Serving: `serve/` (FastAPI in Docker)
- Monitoring: `monitoring/` (Prometheus, alert rules, Grafana dashboard)
- Load test: `load/locustfile.py` (Locust)
- Drift detection: `src/drift.py` (Population Stability Index)
- CI: `.github/workflows/ci.yml` (retrain, quality gate, tests, image build)

Run `make help` to see every step.
