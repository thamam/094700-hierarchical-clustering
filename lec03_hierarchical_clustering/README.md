# Lecture 3 — Hierarchical Clustering

Course: **094700 Introduction to Data Science and Engineering**, Technion  
Lecturer: Dr. Tomer Harari Hamam · Winter 2026  
Based on: *Introduction to Data Mining*, Tan, Steinbach and Kumar

This lecture folder has two parts. Run each from its own directory.

## `demo/` — walkthrough script

A Python script that follows the lecture slides in order: a from-scratch agglomerative implementation, the worked examples from the slides (MIN, MAX, Group Average, Centroid, Ward), checks against `scipy` and `sklearn`, and figures written to `demo/lec3_figures/`. A pre-built copy of those figures is already in that folder.

```bash
cd lec03_hierarchical_clustering/demo
make init
make run     # or: make show   to open the figure windows
```

See [`demo/README.md`](demo/README.md) for the slide-by-slide topic map and extra options.

## `clustering_gui/` — interactive browser app

A Plotly Dash app for live use in class: generate a 2-D dataset, pick a cluster distance, and watch the scatter plot and the dendrogram grow merge by merge. Built for a projector (large type, high contrast, colorblind-safe colors).

```bash
cd lec03_hierarchical_clustering/clustering_gui
make init
make run     # then open http://127.0.0.1:8050
make test    # self-test, no browser needed
```

See [`clustering_gui/README.md`](clustering_gui/README.md) for usage notes.

The public Render deployment is defined by the Blueprint at the repository root (`render.yaml`), which builds this folder as a Docker web service (`rootDir: lec03_hierarchical_clustering/clustering_gui`).
