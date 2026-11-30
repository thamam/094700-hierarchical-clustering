# 094700 Lecture 3 — Hierarchical Clustering demo
# Paths in recipes are quoted so this still works when a parent folder
# contains spaces (e.g. '094700 /2026-Winter').
#
#   make            show this help
#   make init       create .venv and install dependencies
#   make run        run the demo (saves figures to lec3_figures/)
#   make show       run the demo and open figure windows
#   make clean      remove generated figures and __pycache__
#   make distclean  also remove .venv

PYTHON ?= python3
VENV   := .venv
SCRIPT := lec3_hierarchical_clustering_demo.py
REQ    := requirements.txt

.DEFAULT_GOAL := help

.PHONY: help init run show clean distclean

help:
	@printf '%s\n' \
		'094700 Lecture 3 — Hierarchical Clustering demo' \
		'' \
		'Usage:  make [target]          PYTHON=$(PYTHON) by default' \
		'' \
		'  make init       Create .venv (python3 -m venv), upgrade pip,' \
		'                  and install $(REQ). Safe to re-run.' \
		'  make run        Run the demo with the venv Python (runs init first).' \
		'                  Figures are written to lec3_figures/ next to the script.' \
		'  make show       Same as run, but also open figure windows (--show).' \
		'  make clean      Remove lec3_figures/ and __pycache__.' \
		'  make distclean  clean, then also remove .venv.' \
		'  make help       Show this help (default).' \
		'' \
		'Override the system interpreter if needed:' \
		'  make init PYTHON=/opt/homebrew/bin/python3'

init: $(VENV)/.installed

$(VENV)/.installed: $(REQ)
	$(PYTHON) -m venv "$(VENV)"
	"$(VENV)/bin/python" -m pip install --upgrade pip
	"$(VENV)/bin/python" -m pip install -r "$(REQ)"
	@touch "$(VENV)/.installed"

run: init
	"$(VENV)/bin/python" "$(SCRIPT)"

show: init
	"$(VENV)/bin/python" "$(SCRIPT)" --show

clean:
	rm -rf lec3_figures __pycache__
	@find . -name '*.pyc' -delete 2>/dev/null || true

distclean: clean
	rm -rf "$(VENV)"
