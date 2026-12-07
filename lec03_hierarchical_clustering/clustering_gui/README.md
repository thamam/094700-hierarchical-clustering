# 094700 Hierarchical Clustering (Lecture 3)

An interactive browser app for the Technion course **094700 Introduction to Data Science and Engineering**, taught by Dr. Tomer Harari Hamam (Winter 2026). Based on *Introduction to Data Mining* (Tan, Steinbach and Kumar).

Generate a 2-D dataset, pick a cluster distance from the lecture table (**MIN, MAX, Group Average, Centroid, Ward**), and watch the scatter plot and the dendrogram grow merge by merge. You can cut the tree at any K, compare the five methods, score a cut with ARI and the silhouette coefficient, measure the distance between two points, and view the similarity matrix.

The app is built for a projector: large type, high contrast, and colorblind-safe colors. Each visitor has their own session — your data, cache, and animation are not shared with anyone else.

This folder is `lec03_hierarchical_clustering/clustering_gui/` in the course repository. Run every command below from this folder; the Makefile targets are unchanged. It is the public source for a [Render](https://render.com/) deployment. The Blueprint at the repository root (`render.yaml`) sets `rootDir: lec03_hierarchical_clustering/clustering_gui` so Render builds this folder with Docker. In public mode (`PUBLIC_MODE=1`, the default in the Docker image), Export offers a browser download of the PNG and PDF and does not write files on the server.

## How to run it locally

Python 3 is assumed (Homebrew's `python3` is fine). From this folder (`lec03_hierarchical_clustering/clustering_gui`):

```bash
make init    # create .venv and install dash, plotly, numpy, scipy, scikit-learn, matplotlib
make run     # start the app, then open http://127.0.0.1:8050 in Chrome or Safari
```

`make run` calls `make init` first, so a single `make run` is enough on a fresh copy. Press **Ctrl+C** in the terminal to stop the app. Other targets:

```bash
make show        # like run, and also opens the browser for you
make test        # self-test (about 10 s, no browser needed)
make clean       # remove exports/ and __pycache__
make distclean   # also remove .venv
make             # print the target list
```

Overrides: `make init PYTHON=/opt/homebrew/bin/python3`, `make run PORT=8060`.
You can also run it directly: `.venv/bin/python app.py --port 8050 --open`.

Tip for class: the default view fits 1920×1080 and 1366×768 without scrolling. Advanced options are folded away (click ▸ to open them), and the left sidebar has three tabs: **Data**, **Clustering** and **Tools**.

## How to use it

1. Either click a **Prepared example** tile (see below) or adjust the data controls and press **Generate data**.
2. In the **Clustering** tab pick a linkage (MIN, MAX, Group Average, Centroid, or Ward); the point metric is in a fold below. Centroid and Ward always use Euclidean distance.
3. Press **▶ Run** (or **Run all 5**, under **Advanced**). **▶ Play** grows the tree step by step; step buttons, speed and the replay slider are under **Advanced**.
4. Move **K** to cut the dendrogram live. **ARI** scores the cut against the true labels. **silhouette** is the mean silhouette coefficient of that cut (textbook formula: *sᵢ* = (*bᵢ* − *aᵢ*) / max(*aᵢ*, *bᵢ*), using the current point metric). It is undefined when K = 1 or K = *n*. Switch the right-hand panel to **Silhouette** for an optional Rousseeuw (1987) plot: one bar per point, sorted within each cluster. A red dashed line is that cluster's mean *s* (cluster coefficient); a blue dashed line is the mean over all points (clustering coefficient). Hover a bar to see *a(i)*, *b(i)* and *s*, and to highlight the point on the scatter plot. Silhouette rewards compact clusters, so it can disagree with ARI on elongated shapes (try the Shape preset).
5. Optional tools (Tools tab): measure the distance between two points, compute the similarity matrix, or export a comparison grid of all five methods (PNG + PDF download).

## Prepared examples

Five fixed setups, each with a short on-screen **What to look for** note. Clicking a tile loads the data, sets the suggested K and linkage, and clears the cache. Press **▶ Run** or **Run all 5** after loading one. **Custom** (or pressing **Generate data**) goes back to ordinary random data.

| Tile | Suggested method and K | What it shows |
|---|---|---|
| 1 · Chaining | MIN, K = 2 | Two blobs joined by a thin bridge. MIN follows the bridge and fuses the blobs; MAX, Group Average and Ward split them correctly. |
| 2 · Outliers | MAX, K = 2 | Two compact clusters plus far-away points. At K = 2, MAX isolates an outlier; try K = 3. Group Average and Ward are more robust. |
| 3 · Shape | MIN, K = 2 | Two long, parallel clusters (or **Two moons**). MIN keeps each shape whole; the other methods cut across them. |
| 4 · Spread & size | MAX, K = 2 | A large, wide cluster next to a small, tight one. MAX (and often Ward) break the wide cluster; Group Average usually keeps both whole. |
| 5 · Inversion | Centroid, K = 2 | The lecture's six-point example. Centroid's last merge sits lower than the previous one, so the dendrogram is non-monotone and there is no clean horizontal cut at K = 2. |

## License

This project is released under the [MIT License](../../LICENSE). Copyright (c) 2026 Tomer Harari Hamam.
