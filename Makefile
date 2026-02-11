# OECD Explainer Agent - Makefile
# Usage examples:
#   make setup
#   make run
#   make ui
#   make demo
#   make report
#   make clean

PYTHON ?= python3
VENV_DIR ?= .venv
BIN := $(VENV_DIR)/bin
PIP := $(BIN)/pip
PY := $(BIN)/python3

.DEFAULT_GOAL := help

help:
	@echo "Targets:"
	@echo "  setup     Create venv and install dependencies"
	@echo "  run       Run the CLI prototype (interactive)"
	@echo "  ui        Run the Streamlit UI"
	@echo "  demo      Run the batch demo runner (writes runs/demo_batch_*.json)"
	@echo "  report    Generate a markdown report from the latest batch"
	@echo "  report-file FILE=...   Generate report from a specific batch file"
	@echo "  fmt       (optional) Format code if ruff is installed"
	@echo "  clean     Remove venv and __pycache__"

$(VENV_DIR):
	$(PYTHON) -m venv $(VENV_DIR)

setup: $(VENV_DIR)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

run: setup
	$(PY) app/prototype.py

ui: setup
	$(BIN)/streamlit run app/ui.py

ui-bedrock: setup
	@export USE_BEDROCK=1; \
	export BEDROCK_MODEL_ID=amazon.nova-micro-v1:0; \
	$(BIN)/streamlit run app/ui.py

demo: setup
	$(PY) app/demo_runner.py

report: setup
	$(PY) app/report_generator.py

report-file: setup
	@test -n "$(FILE)" || (echo "Please provide FILE=path/to/demo_batch.json" && exit 1)
	$(PY) app/report_generator.py $(FILE)

fmt:
	@echo "Formatting with ruff if available..."
	@$(BIN)/ruff format . 2>/dev/null || echo "ruff not installed (skipping)."

clean:
	rm -rf $(VENV_DIR)
	find . -type d -name "__pycache__" -prune -exec rm -rf {} \;
	find . -type f -name "*.pyc" -delete
