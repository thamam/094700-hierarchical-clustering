# 094700 Introduction to Data Science and Engineering

Course code for **094700 Introduction to Data Science and Engineering**, Technion, Winter 2026.

Lecturer: Dr. Tomer Harari Hamam.

The material in this repository follows Prof. Oren Kurland's slides and Tan, Steinbach and Kumar's *Introduction to Data Mining*.

## Lectures

| Lecture | Topic | Folder |
|--------:|-------|--------|
| 2 | K-Means | [`lec02_kmeans/`](lec02_kmeans/) |
| 3 | Hierarchical clustering | [`lec03_hierarchical_clustering/`](lec03_hierarchical_clustering/) |

Each lecture folder has its own README with a short description and run instructions.

## Quick start

```bash
git clone https://github.com/thamam/094700-hierarchical-clustering.git
cd 094700-hierarchical-clustering
```

**Lecture 3 (Python, recommended starting point).** From either lecture-3 folder:

```bash
cd lec03_hierarchical_clustering/clustering_gui
make init    # create .venv and install dependencies
make run     # start the interactive app at http://127.0.0.1:8050
```

`make run` calls `make init` first, so a single `make run` is enough on a fresh copy. Press **Ctrl+C** to stop the app. Other useful targets: `make test`, `make show` (opens the browser), `make clean`.

The walkthrough demo that generates the lecture figures lives in [`lec03_hierarchical_clustering/demo/`](lec03_hierarchical_clustering/demo/) and uses the same `make init` / `make run` commands.

**Lecture 2 (JavaScript).** The K-Means lab is a small web app, not a Python Makefile project:

```bash
cd lec02_kmeans
npm install
npm run dev    # then open http://127.0.0.1:8080
```

Python 3 and Node.js are assumed (Homebrew's `python3` and `node` are fine). Overrides such as `make init PYTHON=/opt/homebrew/bin/python3` and `make run PORT=8060` are documented in each folder's README.

## License

This project is released under the [MIT License](LICENSE). Copyright (c) 2026 Tomer Harari Hamam.
