# 094700 Hierarchical Clustering (Lecture 3)

An interactive browser app for the Technion course **094700 Introduction to Data Science and Engineering**, taught by Dr. Tomer Harari Hamam (Winter 2026). Based on *Introduction to Data Mining* (Tan, Steinbach and Kumar).

Generate a 2-D dataset, pick a cluster distance from the lecture table (**MIN, MAX, Group Average, Centroid, Ward**), and watch the scatter plot and the dendrogram grow merge by merge. You can cut the tree at any K, compare the five methods, measure the distance between two points, and view the similarity matrix.

The app is built for a projector: large type, high contrast, and colorblind-safe colors (Okabe-Ito first, then Paul Tol). Each visitor has their own session — your data, cache, and animation are not shared with anyone else.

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

Tip for class: the layout fits a 1920×1080 screen. On a lower-resolution projector, zoom the browser out (⌘ −) rather than scrolling.

## How to use it

1. Either click a **Prepared example** tile (see below) or adjust the data controls and press **Generate data**.
2. Pick a linkage (MIN, MAX, Group Average, Centroid, or Ward) and a point metric. Centroid and Ward always use Euclidean distance.
3. Press **▶ Run** (or **Run all 5**). In **Animate** mode the tree grows step by step; drag the replay slider or use Play / Pause / step.
4. Move **K** to cut the dendrogram live. **ARI** scores the cut against the true labels.
5. Optional tools: measure the distance between two points, compute the similarity matrix, or export a comparison grid of all five methods (PNG + PDF download).

## What is on the screen

**Prepared examples** (a bar under the title). Five fixed, reproducible setups that each make one point about a cluster distance. Click a tile to load the data, set the suggested K and linkage, and clear the result cache. A short **What to look for** note appears under the tiles (large type, for the projector). **Custom** is the default and means ordinary random data; pressing **Generate data** also returns you to Custom.

| Tile | Suggested method and K | What it shows |
|---|---|---|
| 1 · Chaining | MIN, K = 2 | Two tight blobs joined by a thin bridge. MIN follows the bridge and fuses the blobs, so the K = 2 cut breaks one of them. MAX, Group Average and Ward split the blobs correctly. |
| 2 · Outliers | MAX, K = 2 | Two compact clusters plus two far-away points. At K = 2, MAX isolates an outlier instead of splitting the real clusters. Try K = 3: MAX may still give the outliers their own cluster. Group Average and Ward absorb the outliers and recover the two clusters already at K = 2. |
| 3 · Shape | MIN, K = 2 | Two long, parallel, elongated clusters (toggle **Two moons** for the curved variant). MIN keeps each shape whole; MAX, Group Average and Ward cut straight across because they favour compact, round groups. |
| 4 · Spread & size | MAX, K = 2 | A large, wide cluster next to a small, tight one. MAX breaks the wide cluster and attaches part of it to the tight one (similar-diameter bias). Ward pushes towards equal-variance clusters and also splits the wide one. Group Average lands in between and often keeps both clusters whole. |
| 5 · Inversion | Centroid, K = 2 | The six-point lecture example (three tight pairs). With Centroid, the last merge happens at a smaller height than the one before it, so the dendrogram is non-monotone and there is no clean horizontal cut at K = 2. The other four methods do not invert. |

The data are fixed (they are not re-drawn from the sliders). After you load one, press **▶ Run** or **Run all 5** to compute the dendrogram. You can then switch methods with the tiles or the cached pills, move K, and compare ARI.

**1 · Data** (left)

| Control | Meaning |
|---|---|
| Number of points | 10 to 300 (default 60) |
| True clusters | 1 to 6 (Two moons is always 2) |
| Cluster spread (noise) | standard deviation of each blob, or the noise on moons and circles |
| Shape | Blobs (round), Elongated blobs, Two moons, Concentric circles |
| Outliers (%) | uniform background points, labelled "outlier" in the ground truth |
| Random seed + 🎲 | every dataset is reproducible from its seed |

**Cluster centres: Auto / Manual.** *Auto* places the centres from the seed. *Manual* puts one numbered anchor per true cluster on the scatter plot; drag an anchor to move that cluster, then press **Generate data**. What an anchor means depends on the shape:

| Shape | Anchor |
|---|---|
| Blobs, Elongated blobs | centre of the blob |
| Two moons | mean of the moon (the moon slides there) |
| Concentric circles | centre of the ring (1 = innermost). The anchors start stacked, so the rings start concentric; drag one off to move that ring |

The anchors start where Auto would put the centres, so Manual with untouched anchors gives exactly Auto's data. The seed still sets the scatter of the points around each anchor. Changing *True clusters* adds or removes anchors. Switching back to Auto (and pressing Generate) uses the seed-based centres again.

The data changes **only** when you press **Generate data**. A warning appears if you have moved a control but not pressed it yet. Generating new data **clears the result cache**.

**2 · Cluster distance d(Ci, Cj)**: the five methods of the slide-6 table as large selectable tiles (MIN, MAX, Group Average, Centroid, Ward). The selected method's formula and the slide's "In words" line are shown on one line in the bar under the run controls. Below the tiles is the point-to-point metric ‖x − y‖: Euclidean, Manhattan or Cosine. **Centroid** and **Ward** always use Euclidean distance, and a note on screen explains why: they are defined through cluster means μ and SSE = Σ‖x − μ‖², which only make sense in Euclidean space. Changing the method or the metric never changes the data.

**Run bar** (top)

* **▶ Run** computes the current method and metric. Once a result is cached the button reads **↻ Rerun**, which recomputes it and overwrites the cache.
* **Run all 5** computes all five methods for the current metric.
* **cached:** pills show which methods already have a result for the current metric (a ✓ on green means cached; the black outline marks the selected one). A cached pill is a button: **click it to jump straight to that method's final result** (no recomputation; the method tile follows). Grey pills are not run yet and can't be clicked.
* **Final result / Animate.** In Animate mode the scatter plot and the dendrogram grow together. ⏮ resets, ◀ / ▶| step back and forward, ▶ Play / ⏸ Pause plays automatically, and the speed slider sets 0.5 to 16 merges per second. The **Replay: merge step** slider shows where the animation is (0 … n−1 merges). Drag it to jump to any merge (this pauses playback); it moves along during Play and when stepping. It is greyed out in Final result mode. The two clusters being merged are ringed in black. A dashed orange segment shows *why* they are the closest pair: the closest pair of points for MIN, the farthest pair for MAX, and the two cluster means for the others. The matching dendrogram link is drawn in orange. The status line reads `merge s / n−1, distance = …` (ΔSSE for Ward). While the tree grows, the dendrogram's height axis zooms to the merges done so far.

**K bar** (bottom)

* **K** cuts the tree into K clusters live. Nothing is recomputed, and the cut line is drawn on the dendrogram. Moving K during an animation jumps to the final result.
* **Show true labels** draws each point's true cluster as its marker shape (outliers are ×), while the color is still the found cluster.
* **ARI** is the Adjusted Rand Index between the found clusters and the truth, with outliers counted as one more true label. It is 1 for a perfect match and about 0 for a random one.
* **⤓ Export all 5** builds a grid of all five methods for the current metric at the current K. Each panel shows the scatter plot and a small dendrogram with its cut line, titled with the method, metric, K and ARI. In public mode the grid is offered as a browser download of the PNG and PDF. On a laptop (`make run` without `PUBLIC_MODE`), it is also saved under `exports/` and previewed under the plots. Methods that were not cached yet are computed for the export, which also fills the cache.

**Tools bar** (very bottom)

* **📏 Measure distance (click 2 points)**: with the box ticked, the first click on the scatter plot selects point **A** and the second selects **B**. A third click starts a new pair. You can also type the point numbers into the A and B boxes (hover over a point to see its number); typing turns measuring on. **✕ Clear** removes the pair, and Generate data also clears it. The distance uses the selected point metric. It is labelled on the plot and worked out with numbers on one line in large type, e.g. `d(A, B) = √((−8.51)² + (−1.95)²) = √76.133 = 8.725`. Each metric is drawn differently:
  * **Euclidean** is a straight line from A to B.
  * **Manhattan** is the axis-parallel "city block" path.
  * **Cosine** is two rays from the origin, since it depends only on the angle between them.

  When the box is unticked, clicks do nothing. While measuring during an animation, the black rings around the merging clusters stay, but the orange merge segment is hidden so the two lines can't be confused.

**Similarity matrix** (the slide-5 term; next to the status line)

* **▦ Compute similarity matrix** computes the n × n matrix for the current data and point metric and shows it as a heatmap in place of the dendrogram. The **Dendrogram / Similarity matrix** switch flips between the two views. The heatmap uses the *cividis* colour map, which is designed for colour-vision deficiency. Bright always means close or similar.
* **Values:** *Distances (proximity)*, which is what the slides show ("here: distances"), or *Similarities*. The slides give no similarity formula, so the app uses a standard one and prints it on screen:
  * Euclidean and Manhattan: **S = 1 / (1 + D)**.
  * Cosine: **S = cos θ = 1 − D**, the cosine similarity.
* **Order:** *Dendrogram leaves* orders the rows and columns as the leaves of the current method's dendrogram (press Run first), so the clusters show up as blocks along the diagonal. Black boxes mark the K clusters of the current cut. *Point index* keeps the original order.
* For n ≤ 15 the values are printed in the cells. With A and B selected, their two cells are outlined.
* **⤓ CSV** downloads the matrix exactly as shown, in the same order and with the same values.
* If you change the metric after computing, a note asks you to press Compute again. New data removes the old matrix.

Cluster colors are matched to the true clusters, so the same group keeps the same color when you switch methods. This affects only the colors; the partition and the ARI are unchanged.

## Notes that match the slides

* Dendrogram height = the distance d(Ci, Cj) of the merge (slide 3). For Ward the height shown is the slide-6 quantity **ΔSSE = SSE(Ci ∪ Cj) − SSE(Ci) − SSE(Cj)**. scipy internally uses √(2·ΔSSE); the app converts.
* **Centroid** can produce *inversions*, where a later merge sits lower than an earlier one (slide 12). The app says so in the status line. When there is no clean horizontal cut for the chosen K, it cuts by merge order instead and omits the cut line.
* Merges are final (slide 15). Step through MIN on data with outliers, or on two moons, to watch chaining happen.

## Classroom use vs a public server

`make run` is for your laptop (one user). State already lives in the browser (`dcc.Store`), so several people can share one process without seeing each other's data, cache, animation, or anchors.

On a public host, start the app with `PUBLIC_MODE=1` (the Render Docker image does this). Export then only offers a browser download of the PNG and PDF; it does not write under `exports/`, so visitors cannot fill the disk or see each other's files. `WRITE_EXPORTS=1` forces disk writes even in public mode; `WRITE_EXPORTS=0` disables them.

Input ranges are also enforced on the server (n ≤ 300, and the other slider limits), even if a client bypasses the UI.

## Files

| File | What it is |
|---|---|
| `app.py` | Dash layout and callbacks (UI only) |
| `hc_core.py` | data generation, the five teaching presets, linkage, cutting, ARI, dendrogram geometry, matplotlib export. No Dash, so it can be tested on its own |
| `assets/style.css` | projector-friendly styling, loaded automatically by Dash |
| `tests/test_app.py` | self-test (`make test`): every linkage is checked against a from-scratch slide-6 implementation and scipy, every cut against scipy and sklearn, ARI against sklearn, and the slide-5 similarity matrix and point distances against hand formulas; all callbacks are called directly; each prepared preset is checked against scipy and against the teaching claim |
| `Dockerfile`, `render.yaml` | Render web service (public mode, gunicorn) |
| `exports/` | created on a local export if public mode is off |

Linkages are computed with `scipy.cluster.hierarchy.linkage`. Everything is seeded, so the same settings always give the same picture.

## License

This project is released under the [MIT License](../../LICENSE). Copyright (c) 2026 Tomer Harari Hamam.
