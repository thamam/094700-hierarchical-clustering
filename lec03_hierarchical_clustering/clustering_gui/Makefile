# 094700 Lecture 3 — Hierarchical clustering, interactive browser app (Dash)
# Paths in recipes are quoted so this still works when a parent folder
# contains spaces (e.g. '094700 /2026-Winter').
#
#   make            show this help
#   make init       create .venv and install dependencies
#   make run        start the app at http://127.0.0.1:8050
#   make show       same as run, and open it in the default browser
#   make test       run the self-test (no browser needed)
#   make clean      remove exports/ and __pycache__
#   make distclean  also remove .venv

PYTHON ?= python3
PORT   ?= 8050
HOST   ?= 127.0.0.1
VENV   := .venv
APP    := app.py
REQ    := requirements.txt

.DEFAULT_GOAL := help

.PHONY: help init run show test clean distclean

help:
	@printf '%s\n' \
		'094700 Lecture 3 — Hierarchical clustering, interactive browser app' \
		'' \
		'Usage:  make [target]          PYTHON=$(PYTHON)  PORT=$(PORT) by default' \
		'' \
		'  make init       Create .venv (python3 -m venv), upgrade pip,' \
		'                  and install $(REQ). Safe to re-run.' \
		'  make run        Start the app (runs init first), then open' \
		'                  http://$(HOST):$(PORT) in your browser. Ctrl+C stops it.' \
		'  make show       Same as run, and open the browser automatically.' \
		'  make test       Self-test: checks the linkages against the slide' \
		'                  formulas, scipy and sklearn, and every app callback.' \
		'  make clean      Remove exports/ (exported grids) and __pycache__.' \
		'  make distclean  clean, then also remove .venv.' \
		'  make help       Show this help (default).' \
		'' \
		'Overrides:' \
		'  make init PYTHON=/opt/homebrew/bin/python3' \
		'  make run PORT=8060'

init: $(VENV)/.installed

$(VENV)/.installed: $(REQ)
	$(PYTHON) -m venv "$(VENV)"
	"$(VENV)/bin/python" -m pip install --upgrade pip
	"$(VENV)/bin/python" -m pip install -r "$(REQ)"
	@touch "$(VENV)/.installed"

run: init
	@echo ''
	@echo '  Open http://$(HOST):$(PORT) in your browser  (Ctrl+C to stop)'
	"$(VENV)/bin/python" "$(APP)" --host "$(HOST)" --port "$(PORT)"

show: init
	"$(VENV)/bin/python" "$(APP)" --host "$(HOST)" --port "$(PORT)" --open

test: init
	"$(VENV)/bin/python" "tests/test_app.py"

clean:
	rm -rf exports __pycache__ tests/__pycache__
	@find . -name '*.pyc' -not -path './$(VENV)/*' -delete 2>/dev/null || true

distclean: clean
	rm -rf "$(VENV)"
