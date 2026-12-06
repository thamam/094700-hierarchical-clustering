# Lecture 3 — Hierarchical Clustering

This folder is `lec03_hierarchical_clustering/demo/` in the course repository. Run every command below from this folder; the paths and Makefile targets are unchanged.

Course: **094700 Introduction to Data Science and Engineering**, Technion  
Lecturer: Dr. Tomer Harari Hamam · Winter 2026  
Based on: *Introduction to Data Mining*, Tan, Steinbach and Kumar

`lec3_hierarchical_clustering_demo.py` walks through every idea taught in
Lecture 3, in slide order. It includes a from-scratch (naive) agglomerative
implementation, checks the lecture’s worked examples, compares the merges
against `scipy.cluster.hierarchy` and `sklearn.cluster.AgglomerativeClustering`,
and writes figures to `lec3_figures/` next to the script (`make run` generates them).

## Setup and run (macOS)

Python 3 is assumed (Homebrew’s `python3` is fine). From this folder:

```bash
make init    # create .venv and install numpy, scipy, scikit-learn, matplotlib
make run     # run the demo; figures go to lec3_figures/
make show    # same, and open the figure windows
```

`make run` and `make show` call `make init` first, so a single `make run` is
enough on a fresh copy. To start over:

```bash
make clean       # remove lec3_figures/ and __pycache__
make distclean   # also remove .venv
```

`make` with no arguments prints this target list. If `python3` is not the
interpreter you want:

```bash
make init PYTHON=/opt/homebrew/bin/python3
```

You can also run the script directly once the venv exists:

```bash
.venv/bin/python lec3_hierarchical_clustering_demo.py
.venv/bin/python lec3_hierarchical_clustering_demo.py --show
.venv/bin/python lec3_hierarchical_clustering_demo.py --outdir /tmp/my-figures
```

## Topics, mapped to the slides

| Slides | Topic |
|--------|--------|
| 2 | Hierarchical vs partitional clustering; agglomerative vs divisive |
| 3 | 2-D grid example (points A–G) and the dendrogram |
| 4 | Local merge criteria vs K-means’ global SSE objective |
| 5 | The basic agglomerative algorithm, proximity-matrix updates, 3-point example |
| 6 | Five cluster distances: MIN (single), MAX (complete), group average, centroid, Ward |
| 7–8 | Single link: worked 6-point example, and chaining through noise |
| 9–10 | Complete link: worked example, resistance to chaining, spherical bias |
| 11 | Group average (UPGMA) worked example |
| 12 | Centroid method (including inversion) and Ward’s method |
| 13 | Side-by-side nesting of MIN, MAX, average, and Ward on the same 6 points |
| 14 | Time and space complexity of the naive algorithm, O(n²) / O(n³) |
| 15 | Cutting the dendrogram into *K* clusters; benefits and shortcomings (merges are final) |
| — | Silhouette coefficient (textbook cluster validity, Tan, Steinbach & Kumar; not on the Lecture 3 slides): per-point plot, *s* vs *K*, and a shape example where silhouette disagrees with a correct elongated cut |

Divisive clustering is defined on slide 2 but no specific algorithm is taught.
The script includes a short, clearly labelled illustration only, not a lecture
method. The 6-point example is given as a proximity matrix; Ward’s 2-D picture
uses a classical MDS embedding of that matrix.

The silhouette add-on writes `fig14_silhouette_plot.png`, `fig15_silhouette_vs_K.png` and `fig16_silhouette_vs_shape.png` into `lec3_figures/` alongside the lecture figures.
