.PHONY: install test lint format benchmark ablation api docker

install:
	pip install -e ".[api,dev]"

test:
	pytest -q

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff format src tests

benchmark:
	python -m shoppers.benchmark

ablation:
	python -m shoppers.ablation

api:
	uvicorn shoppers.api:app --reload

docker:
	docker build -t shoppers-api .
