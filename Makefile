
VERSION := $(shell python3 -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
IMAGE ?= money-fraud
GIT_SHA := $(shell git rev-parse --short HEAD 2>/dev/null || echo nogit)
SOURCE ?=
LABELS := $(if $(SOURCE),--label org.opencontainers.image.source=$(SOURCE))
GATE_SPLIT ?= holdout

.PHONY: champion register install lint test validate gate build up version ci publish

install:
	python3 -m pip install -r requirements.txt
	python3 -m pip install -e ".[dev]"

lint:
	ruff check src tests

test:
	pytest -q

validate:
	money-validate

gate:
	money-gate --split $(GATE_SPLIT)

build:
	docker build --build-arg APP_VERSION=$(VERSION) -t $(IMAGE):$(VERSION) -t $(IMAGE):$(VERSION)-$(GIT_SHA) $(LABELS) .

publish:
	docker push $(IMAGE):$(VERSION)
	docker push $(IMAGE):$(VERSION)-$(GIT_SHA)

up:
	APP_VERSION=$(VERSION) docker compose up -d --build

version:
	@echo $(VERSION)

train:
	money-train
	
ci: lint test validate gate build

register: train
	money-registry register

champion:
	money-registry alias champion $(V)
	docker compose restart api
