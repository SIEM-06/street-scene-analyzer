# street-scene-analyzer: common tasks. `make all` reproduces everything from a clean clone.
PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin

.PHONY: help venv install models data lint format test reports benchmarks slides serve demo all clean

help:
	@echo "make install     create .venv and install the package with dev extras"
	@echo "make models      download the ONNX models (checksums verified)"
	@echo "make test        ruff + pytest (no models or network needed)"
	@echo "make reports     regenerate the reports that need no dataset download"
	@echo "make data        download the public benchmark subsets into data/ (about 450 MB)"
	@echo "make benchmarks  regenerate the reports that need data/ (faces, plates, counting)"
	@echo "make slides      rebuild docs/slides/slides.pptx and slides.pdf"
	@echo "make serve       start the demo service on http://127.0.0.1:8000"
	@echo "make all         install, models, test, data, every report, slides"

venv:
	test -d $(VENV) || $(PYTHON) -m venv $(VENV)

install: venv
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

models:
	$(BIN)/python scripts/download_models.py --all

data:
	$(BIN)/python scripts/download_data.py

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

test: lint
	$(BIN)/pytest -q

# needs: models + tesseract (tur, eng). No dataset download.
reports:
	$(BIN)/python scripts/eval_enhance.py
	$(BIN)/python scripts/eval_composition.py
	$(BIN)/python scripts/make_examples.py
	$(BIN)/street-scene benchmark samples --repeat 3 --report reports/latency.json
	$(BIN)/street-scene benchmark samples --repeat 3 --fast --report reports/latency_fast.json
	$(BIN)/python scripts/eval_ocr.py

# needs: models + data/
benchmarks:
	$(BIN)/python scripts/eval_enhance.py
	$(BIN)/python scripts/eval_counting.py
	$(BIN)/python scripts/eval_anonymise.py
	$(BIN)/python scripts/render_results.py --update-readme

slides:
	$(BIN)/python docs/slides/build_slides.py

demo:
	$(BIN)/street-scene analyze samples --out out

serve:
	$(BIN)/uvicorn app.main:app --host 127.0.0.1 --port 8000

all: install models test data reports benchmarks slides

clean:
	rm -rf out .pytest_cache .ruff_cache build dist
