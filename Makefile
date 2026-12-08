# Shortcuts for every step. Run `make help` to list them.
PYTHON ?= python3.11
VENV   := .venv
PY     := $(VENV)/bin/python
# DVC runs the stage commands ("python src/...") so the venv must be first on PATH
DVC    := PATH="$(CURDIR)/$(VENV)/bin:$$PATH" $(VENV)/bin/dvc

.PHONY: help setup pipeline dag train experiments ui gate export test serve up status load drift down clean

help:            ## List all commands
	@grep -E '^[a-z]+:.*##' Makefile | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

setup:           ## Create the virtual environment and install packages
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

pipeline:        ## Run the whole DVC pipeline (only stages whose inputs changed re-run)
	$(DVC) repro

dag:             ## Draw the pipeline stages
	$(DVC) dag

train:           ## DVC: ingest, preprocess, train and register (maybe promote)
	$(DVC) repro register

experiments:     ## Two ad-hoc runs outside DVC to see tracking and the promotion gate
	$(PY) src/train.py --max-depth 2 --n-estimators 50 && $(PY) src/register.py
	$(PY) src/train.py --max-depth 8 --learning-rate 0.05 && $(PY) src/register.py

ui:              ## Open the MLflow UI at http://localhost:5000
	$(VENV)/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

gate:            ## Fail if the last trained model is below the quality bar
	$(PY) src/quality_gate.py

export:          ## Copy the champion model + threshold into serve/
	$(PY) src/export_model.py

test:            ## Run the API tests
	$(PY) -m pytest -q

serve:           ## Run the API without Docker on http://localhost:8000
	cd serve && ../$(VENV)/bin/uvicorn app:app --port 8000

up:              ## Build and start API + Prometheus + Grafana in Docker
	docker compose up --build -d

status:          ## Show running containers
	docker compose ps

load:            ## 2-minute load test with 50 users
	$(VENV)/bin/locust -f load/locustfile.py --headless -u 50 -r 10 -t 2m --host http://localhost:8000

drift:           ## Data drift check, normal vs simulated attacker shift
	$(PY) src/drift.py

down:            ## Stop all containers
	docker compose down

clean:           ## Delete generated data, models and MLflow history
	rm -rf data reports mlruns mlflow.db metrics.json .dvc/cache .dvc/tmp serve/model.json serve/threshold.json serve/model_version.txt
