IMAGE ?= bondengine:latest

.PHONY: run build test serve bench local-test lint cov

run: build            ## build + run end-to-end demo on sample data
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build           ## full test suite inside the container
	docker run --rm $(IMAGE) pytest

serve: build          ## HTTP API + UI on http://localhost:8000
	docker run --rm -p 8000:8000 $(IMAGE) bondengine serve --host 0.0.0.0

bench: build
	docker run --rm $(IMAGE) bondengine bench

local-test:
	uv run pytest

lint:
	uv run ruff check src tests

cov:
	uv run pytest --cov --cov-report=term-missing
