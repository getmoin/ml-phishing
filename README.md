# Phishing detector: an end-to-end MLOps project

Train, track, register, serve, monitor, load-test and drift-check a phishing website classifier, all locally.

- Pipeline orchestration: `dvc.yaml` + `params.yaml` (DVC), see below
- Training and evaluation: `src/train.py` (scikit-learn, XGBoost, MLflow)
- Model registry and promotion gate: `src/register.py`, MLflow registry, `champion` alias
- Serving: `serve/` (FastAPI in Docker)
- Monitoring: `monitoring/` (Prometheus, alert rules, Grafana dashboard)
- Load test: `load/locustfile.py` (Locust)
- Drift detection: `src/drift.py` (Population Stability Index)
- CI: `.github/workflows/ci.yml` (runs the DVC pipeline, tests, image build)

Run `make help` to see every step.

## The DVC pipeline

`dvc.yaml` defines the model pipeline as a DAG; `params.yaml` holds every tunable value.
Run it all with `make pipeline` (`dvc repro`). DVC hashes each stage's inputs, so a second
run skips everything, and changing e.g. `train.max_depth` re-runs only `train` and what follows.

```mermaid
flowchart TD
    ingest["ingest<br/>OpenML -> data/raw.csv"] --> preprocess["preprocess<br/>validate, label, split 70/15/15"]
    preprocess --> train["train<br/>baseline + XGBoost -> MLflow, metrics.json"]
    train --> register["register<br/>new registry version, promote if better"]
    train --> gate
    register --> gate{"gate<br/>PR-AUC and recall above the bar?"}
    register --> export
    gate --> export["export<br/>champion -> serve/"]
    preprocess --> drift
    export --> drift["drift<br/>PSI normal vs simulated shift"]
```

| Stage | Script | Reads | Writes |
|---|---|---|---|
| ingest | `src/ingest.py` | OpenML | `data/raw.csv` |
| preprocess | `src/preprocess.py` | `data/raw.csv` | `data/{train,val,test}.csv` |
| train | `src/train.py` | the three splits | `metrics.json`, `reports/train.json`, MLflow run |
| register | `src/register.py` | `reports/train.json` | `reports/register.json`, registry version, `champion` alias |
| gate | `src/quality_gate.py` | `metrics.json` | `reports/quality_gate.json` (exit 1 stops the pipeline) |
| export | `src/export_model.py` | champion in the registry | `serve/model.json`, `threshold.json`, `model_version.txt` |
| drift | `src/drift.py` | train/test data + exported model | `reports/drift.json` |

Handy commands: `make dag`, `.venv/bin/dvc status`, `.venv/bin/dvc metrics show`,
`.venv/bin/dvc params diff`.

MLflow's own state (`mlflow.db`, `mlruns/`) is intentionally not a DVC output: DVC deletes a
stage's outputs before re-running it, which would wipe the registry history.
