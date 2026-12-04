# Mobile-money fraud scoring

Scores TRANSFER and CASH_OUT transactions (PaySim) for fraud risk. Packages the given model from the task notebook.

## Requirements
Python 3.12 with the venv module, and Docker with Docker Compose. On Ubuntu:
```bash
sudo apt install python3 python3-venv
```
The PaySim CSV is downloaded from Kaggle on first use (kagglehub), or place it in data/raw/paysim/.

## Install
Run these from this folder, the one with pyproject.toml:
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -e ".[dev]"
cp env.example .env
```

## Test
```bash
pytest
```

## Train
```bash
money-train
```
The model and the receiver memory are saved to models/. Shared settings are in config/config.yaml; settings for your machine go in .env.

## Run the API
Build the image and start the API with PostgreSQL, Prometheus and Grafana:
```bash
docker build -t money-fraud:0.1 .
docker compose up --build
```
Check that the API is running:
```bash
curl http://localhost:8000/health
```
Stop everything:
```bash
docker compose down
```
Do not put models/ in .dockerignore: the image needs the saved files.

## The pipeline

`make ci` runs every check in order and stops at the first failure.

| Command | What it does |
|---|---|
| `make install` | Installs the dependencies and the package with its dev tools |
| `make lint` | Runs Ruff on `src` and `tests` |
| `make test` | Runs the unit tests |
| `make validate` | Checks the data and the frozen holdout against the schema and verifies the holdout fingerprint |
| `make gate` | Trains the model and scores the frozen holdout (steps 577-718); exits 1 if the metric is below the threshold, 2 if the holdout changed, 3 if a file is missing |
| `make gate GATE_SPLIT=random` | Scores a random 20% split of the training period, for comparison |
| `make train` | Trains the model and saves the model and receiver memory |
| `make build` | Builds the Docker image, tagged with the version and the commit |
| `make publish` | Pushes both image tags to the registry |
| `make ci` | Runs lint, test, validate, gate, train and build |

The gate metric and threshold are set in `config/config.yaml`.

## Continuous integration

On every push and pull request, GitHub Actions (`.github/workflows/ci.yml`) starts a clean machine, installs the project, downloads the processed PaySim data from the `data_v1` release, and runs `make ci`.

On a push to `main`, and only if every check passed, the workflow publishes the image to `ghcr.io/reubenmifsud13/money-fraud` with two tags: the version (for example `0.4.0`) and the version with the short commit hash.

To release a new version, change `version` in `pyproject.toml` and push to `main`. The tag, the image and `MODEL_VERSION` follow.
