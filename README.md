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

## Tracking and the model registry

Start the services (database, API and MLflow):

    make up

MLflow is at http://localhost:5000. Train and record a run, then register it. A run is registered only if it passed the gate, came from committed code and used the forward split:

    make register

Other runs, recorded for comparison and never registered:

    money-train --split random
    money-train --neg-sample 0.2

List versions and aliases, and name the version that production serves:

    money-registry show
    money-registry alias champion 1
    money-registry alias challenger 2

Attach a model card to a version:

    money-registry card 1 docs/model_card.md

## Serving and rollback

The image holds code only. When the API starts it loads the `champion` model and its receiver memory from the registry.

    curl localhost:8888/health      # alive: the process is running
    curl localhost:8888/ready       # ready: a model is loaded, and which version

`/ready` answers 503 until a model is loaded, and `/score` refuses with 503 too. The API keeps retrying, so it becomes ready by itself once MLflow is up.

To roll back, move the alias and restart the API. Allow about 30 seconds, then check `/ready`:

    make champion V=1

Every stored prediction names the version that made it:

    docker compose exec db psql -U money -d money -c "SELECT step, transaction_type, probability, model_version FROM predictions ORDER BY id DESC LIMIT 5;"
