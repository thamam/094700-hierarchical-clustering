#!/usr/bin/env python3
"""
Self-test for the Lecture 3 clustering GUI (no browser needed).

    make test            # or:  .venv/bin/python tests/test_app.py

What is checked
  1. Data generation: sizes, outlier counts, all shapes, reproducible seeds.
  2. Linkage merge heights vs a from-scratch implementation of the slide-6
     formulas (MIN, MAX, Group Average, Centroid, Ward's ΔSSE), and vs scipy.
  3. Cutting into K clusters vs scipy.fcluster and sklearn
     AgglomerativeClustering; ARI vs sklearn.adjusted_rand_score;
     silhouette (textbook a_i/b_i formula) vs sklearn.silhouette_score
     and silhouette_samples, including K=1 and K=n.
  4. The Dash callbacks, called directly: Generate clears the cache, Run /
     Rerun / Run all 5 fill it, switching linkage or metric never touches the
     data, Centroid/Ward are forced to Euclidean, the K slider is a pure
     redraw, playback controls, and Export writes a PNG + PDF.
  5. Two-point distance (clicks / typed indices, overlay, worked formula)
     and the similarity matrix (slide-5 example, similarity transforms,
     dendrogram leaf order, cluster boxes, pair highlight, CSV).
  6. Round 3: clickable cached pills, manual cluster centres (anchors,
     dragging, Generate), the replay slider, and the one-line formulas.
  7. Multi-user / public-host guards: server-side input caps, PUBLIC_MODE
     skips the exports/ disk write, and `server = app.server` for gunicorn.
  8. Prepared teaching presets: each of the five examples (plus the two-moons
     shape variant) is fixed and reproducible; scipy linkage / fcluster agree
     with the app; the claimed ARI pattern holds for every linkage; Centroid
     inversion is non-monotone; the Dash loader clears the cache, sets K and
     the suggested linkage, and shows the on-screen note.
Every check prints a line; the script exits non-zero on the first failure.
"""
from __future__ import annotations

import sys
import tempfile
from contextvars import copy_context
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    adjusted_rand_score, silhouette_samples as sk_sil_samples,
    silhouette_score as sk_sil_score,
)

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import hc_core as hc  # noqa: E402

N_CHECKS = 0


def check(cond, msg):
    global N_CHECKS
    if not cond:
        print(f"  FAIL  {msg}")
        sys.exit(1)
    N_CHECKS += 1
    print(f"  ok    {msg}")


# ---------------------------------------------------------------------------
# A deliberately naive agglomerative clustering, straight from slide 6.
# O(n^3) and slow, but every line maps to a formula in the lecture.
# ---------------------------------------------------------------------------
def naive_merge_heights(X, method, metric="euclidean"):
    clusters = [[i] for i in range(len(X))]
    D = squareform(pdist(X, metric))
    heights = []

    def sse(idx):
        mu = X[idx].mean(axis=0)
        return float(((X[idx] - mu) ** 2).sum())

    def d(A, B):
        if method == "single":                       # MIN
            return D[np.ix_(A, B)].min()
        if method == "complete":                     # MAX
            return D[np.ix_(A, B)].max()
        if method == "average":                      # Group Average
            return D[np.ix_(A, B)].mean()
        if method == "centroid":                     # ||mu_i - mu_j||
            return np.linalg.norm(X[A].mean(0) - X[B].mean(0))
        if method == "ward":                         # ΔSSE
            return sse(A + B) - sse(A) - sse(B)
        raise ValueError(method)

    while len(clusters) > 1:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                v = d(clusters[i], clusters[j])
                if best is None or v < best[0]:
                    best = (v, i, j)
        v, i, j = best
        heights.append(v)
        merged = clusters[i] + clusters[j]
        clusters = [c for t, c in enumerate(clusters) if t not in (i, j)]
        clusters.append(merged)
    return np.array(heights)


def test_data_generation():
    print("\n[1] Data generation")
    for shape in hc.SHAPES:
        for n in (10, 60, 300):
            for k in (1, 3, 6):
                for out in (0, 5, 20):
                    p = hc.DataParams(n=n, k=k, spread=0.8, shape=shape,
                                      outlier_pct=out, seed=7)
                    X, y = hc.generate_data(p)
                    assert X.shape == (n, 2) and y.shape == (n,), (shape, n, k)
                    assert np.isfinite(X).all()
                    assert (y == hc.OUTLIER_LABEL).sum() == min(round(n * out / 100), n - 2)
                    true_k = len(set(y[y >= 0]))
                    assert true_k == hc.true_cluster_count(p) or n < 2 * k
    check(True, "all shapes x n in {10,60,300} x k in {1,3,6} x outliers {0,5,20}%: "
                "right sizes, outlier counts and cluster counts")
    p = hc.DataParams(seed=123)
    X1, y1 = hc.generate_data(p)
    X2, y2 = hc.generate_data(p)
    check(np.array_equal(X1, X2) and np.array_equal(y1, y2), "same seed -> identical data")
    X3, _ = hc.generate_data(hc.DataParams(seed=124))
    check(not np.allclose(X1, X3), "different seed -> different data")


def test_linkage_against_slides_and_scipy():
    print("\n[2] Linkage vs slide-6 formulas (naive code) and scipy")
    X, _ = hc.generate_data(hc.DataParams(n=28, k=3, shape="blobs",
                                          outlier_pct=10, seed=3))
    for m in hc.LINKAGES:
        for metric in hc.METRICS:
            em = hc.effective_metric(m, metric)
            Z = hc.compute_linkage(X, m, metric)
            mine = hc.display_heights(Z, m)
            ref = naive_merge_heights(X, m, em)
            ok = np.allclose(np.sort(mine), np.sort(ref), atol=1e-9) if m != "centroid" \
                else np.allclose(mine, ref, atol=1e-9)
            check(ok, f"{hc.LINKAGE_LABEL[m]:<20} {hc.METRIC_LABEL[metric]:<9} "
                      f"(uses {hc.METRIC_LABEL[em]}): merge heights match slide formula")
    # direct scipy comparison
    for m in ("single", "complete", "average"):
        for metric in hc.METRICS:
            check(np.allclose(hc.compute_linkage(X, m, metric),
                              linkage(pdist(X, metric), method=m)),
                  f"{hc.LINKAGE_SHORT[m]} {metric}: identical to scipy linkage")
    for m in ("centroid", "ward"):
        for metric in hc.METRICS:
            check(np.allclose(hc.compute_linkage(X, m, metric), linkage(X, method=m)),
                  f"{hc.LINKAGE_SHORT[m]} with '{metric}' requested == scipy Euclidean")
    # the slide-6 Ward example: two singletons at distance d -> ΔSSE = d^2/2
    P = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 2.0]])
    Zw = hc.compute_linkage(P, "ward", "euclidean")
    check(abs(hc.display_heights(Zw, "ward")[0] - 0.5) < 1e-12,
          "Ward on slide-5 points: first ΔSSE = 1²/2 = 0.5")
    Zs = hc.compute_linkage(P, "single", "euclidean")
    check(np.allclose(Zs[:, 2], [1, np.sqrt(5)]),
          "MIN on slide-5 points (0,0),(1,0),(2,2): heights 1 and √5")


def test_cut_and_ari():
    print("\n[3] Cut at K vs scipy fcluster / sklearn, ARI vs sklearn")
    for shape in hc.SHAPES:
        X, y = hc.generate_data(hc.DataParams(n=80, k=3, shape=shape,
                                              outlier_pct=5, seed=11))
        n = len(X)
        for m in hc.LINKAGES:
            Z = hc.compute_linkage(X, m, "euclidean")
            for k in (1, 2, 3, 5, 8):
                lab = hc.cut_k(Z, n, k)
                assert len(np.unique(lab)) == k
                if not hc.has_inversion(Z):
                    ref = fcluster(Z, k, criterion="maxclust")
                    # ties in heights can make maxclust return a different K
                    if len(np.unique(ref)) == k:
                        assert adjusted_rand_score(ref, lab) == 1.0, (shape, m, k)
                if m != "centroid":
                    sk = AgglomerativeClustering(n_clusters=k, linkage=m).fit_predict(X)
                    assert adjusted_rand_score(sk, lab) == 1.0, (shape, m, k)
                assert abs(hc.ari(y, lab) - adjusted_rand_score(y, lab)) < 1e-12
                col = hc.color_labels(Z, n, k, y)   # recoloured, same partition
                assert adjusted_rand_score(col, lab) == 1.0 and len(np.unique(col)) == k
        check(True, f"{shape:<8}: cut_k(K) == fcluster == sklearn for all 5 linkages, "
                    "K in {1,2,3,5,8}; ARI == sklearn; colour matching keeps the partition")
    # sklearn with non-Euclidean metrics
    X, y = hc.generate_data(hc.DataParams(n=60, seed=5))
    for m in ("single", "complete", "average"):
        for metric, skm in (("cityblock", "manhattan"), ("cosine", "cosine")):
            Z = hc.compute_linkage(X, m, metric)
            sk = AgglomerativeClustering(n_clusters=4, linkage=m,
                                         metric=skm).fit_predict(X)
            check(adjusted_rand_score(sk, hc.cut_k(Z, 60, 4)) == 1.0,
                  f"{hc.LINKAGE_SHORT[m]} + {hc.METRIC_LABEL[metric]}: K=4 cut == sklearn")
    # cut line lies between the right two merges
    Z = hc.compute_linkage(X, "average", "euclidean")
    for k in (2, 3, 4, 6):
        h = hc.cut_height(Z, "average", 60, k)
        check(len(np.unique(fcluster(Z, h, criterion="distance"))) == k,
              f"cut line at height {h:.3f} gives exactly K={k} clusters")


# ---------------------------------------------------------------------------
# Dash callbacks, called directly with a faked callback context
# ---------------------------------------------------------------------------
def call(fn, trigger, *args):
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    def run():
        context_value.set(AttributeDict(
            triggered_inputs=[{"prop_id": f"{trigger}.n_clicks", "value": 1}]))
        return fn(*args)
    return copy_context().run(run)


def test_callbacks():
    print("\n[4] Dash callbacks")
    import app as A
    from dash import no_update
    tmp = Path(tempfile.mkdtemp(prefix="lec3 exports "))
    A.EXPORT_DIR = tmp
    A.PUBLIC_MODE = False

    layout = A.build_layout()
    check(layout is not None, "layout builds")
    ctl = dict(n=60, k=3, spread=0.8, shape="blobs", out=5, seed=42)

    def actions(trigger, data, cache, method="single", metric="euclidean",
                mode="final", kval=3, **over):
        c = {**ctl, **over}
        return call(A.actions, trigger, 1, 1, 1, 1, c["n"], c["k"], c["spread"],
                    c["shape"], c["out"], c["seed"], data, cache, method, metric,
                    mode, kval)

    # Generate
    out = actions("btn-generate", None, {"stale": [1]})
    data, cache = out[0], out[1]
    check(len(data["X"]) == 60 and cache == {}, "Generate: new data, cache cleared")
    out2 = actions("btn-generate", data, {"x": 1}, seed=42)
    check(out2[0]["X"] == data["X"], "Generate with same seed reproduces the data")
    out3 = actions("btn-generate", data, {}, shape="moons", n=120, seed=9)
    check(len(out3[0]["X"]) == 120 and out3[4] == 2, "moons, n=120: K reset to 2")

    # Run, cache, Rerun
    out = actions("btn-run", data, cache, "single", "euclidean")
    cache = out[1]
    check(list(cache) == ["single|euclidean"] and out[0] is no_update,
          "Run MIN: cached, data untouched")
    r = A.render(data, cache, "single", "euclidean", "final", 59, 3, [])
    check(r[5] == "↻ Rerun", "Run button turns into 'Rerun' for a cached method")
    r = A.render(data, cache, "complete", "euclidean", "final", 59, 3, [])
    check(r[5] == "▶ Run" and "not run yet" in r[2], "uncached MAX shows 'not run yet'")
    badges = [b.children for b in r[4][1:]]
    check(badges[0].startswith("✓") and all(b.startswith("·") for b in badges[1:]),
          "cached-status badges: only MIN ticked")
    out = actions("btn-run", data, cache, "single", "euclidean", mode="animate")
    check(out[2] == 0 and out[3] is True, "Run in Animate mode starts playing at merge 0")

    # Metric handling
    out = actions("btn-run", data, cache, "ward", "cosine")
    check("ward|euclidean" in out[1] and "ward|cosine" not in out[1],
          "Ward with Cosine selected is computed (and cached) as Euclidean")
    opts, note, _ = A.linkage_ui("centroid")
    check(all(o["disabled"] for o in opts if o["value"] != "euclidean") and "Euclidean" in note,
          "Centroid: other metrics disabled + explanatory note shown")
    opts, note, _ = A.linkage_ui("average")
    check(not any(o["disabled"] for o in opts) and note == "",
          "Group Average: all metrics enabled, no note")

    # Run all 5
    out = actions("btn-runall", data, {}, "single", "cityblock")
    cache_m = out[1]
    check(sorted(cache_m) == sorted(["single|cityblock", "complete|cityblock",
                                     "average|cityblock", "centroid|euclidean",
                                     "ward|euclidean"]),
          "Run all 5 (Manhattan): 5 entries, Centroid/Ward stored as Euclidean")
    r = A.render(data, cache_m, "average", "cityblock", "final", 59, 3, [])
    check(all(b.children.startswith("✓") for b in r[4][1:]), "all 5 badges ticked")

    # Every view renders; K is a pure redraw
    for m in hc.LINKAGES:
        for metric in hc.METRICS:
            cc = actions("btn-runall", data, {}, m, metric)[1]
            for k in (1, 2, 3, 7, 20):
                sc, dd, status, ari_txt, *_ = A.render(data, cc, m, metric, "final",
                                                       59, k, ["on"])
                assert f"K = {k}" in status and ari_txt.startswith(f"ARI (K = {k})")
            for step in (0, 1, 30, 59):
                sc, dd, status, ari_txt, *_ = A.render(data, cc, m, metric, "animate",
                                                       step, 3, [])
                assert f"merge {step} / 59" in status
    check(True, "render(): 5 linkages x 3 metrics x K in {1,2,3,7,20} (final) and "
                "steps {0,1,30,59} (animate) all draw")
    X, y = A.unpack(data)
    Z = A.get_Z(cache_m, "average", "cityblock")
    _, _, _, ari_txt, *_ = A.render(data, cache_m, "average", "cityblock", "final", 59, 4, [])
    ref = adjusted_rand_score(y, hc.cut_k(Z, 60, 4))
    check(ari_txt == f"ARI (K = 4) = {ref:.3f}", f"displayed ARI equals sklearn ({ref:.3f})")
    sc, dd, *_ = A.render(data, cache_m, "average", "cityblock", "final", 59, 4, [])
    shapes = [s for s in dd.layout.shapes if s.type == "line"]
    check(len(shapes) == 1 and abs(shapes[0].y0 - hc.cut_height(Z, "average", 60, 4)) < 1e-12,
          "dendrogram draws the K=4 cut line at the right height")
    sc, dd, status, *_ = A.render(data, cache_m, "average", "cityblock", "animate", 10, 4, [])
    check("merge 10 / 59, distance = " in status
          and f"{hc.display_heights(Z, 'average')[9]:.3g}" in status,
          "animation status shows the merge distance of the current step")
    check(len(sc.data) == 4, "animation highlights the two merging clusters + witness segment")

    # Playback state machine
    ps = A.playback_step
    check(ps("btn-fwd", 5, False, 60, "animate") == (6, False), "step forward")
    check(ps("btn-back", 0, False, 60, "animate") == (0, False), "step back clamps at 0")
    check(ps("btn-reset", 33, True, 60, "animate") == (0, False), "reset")
    check(ps("btn-play", 10, False, 60, "animate") == (10, True), "play from current step")
    check(ps("btn-play", 10, True, 60, "animate") == (10, False), "pause")
    check(ps("btn-play", 59, False, 60, "animate") == (0, True), "play at the end restarts")
    check(ps("tick", 58, True, 60, "animate") == (59, False), "auto-stop at the last merge")
    check(ps("mode", 4, False, 60, "final") == (59, False), "Final result jumps to the end")
    s, p, mode = call(A.playback, "k", 0, 0, 0, 0, 0, "animate", 5, 12, True, data)
    check((s, p, mode) == (59, False, "final"), "moving K while animating -> Final result")
    check(A.timer(True, 6)[1] == int(1000 / 16), "speed slider -> 16 merges/s interval")

    # Dirty indicator
    msg = A.dirty(61, 3, 0.8, "blobs", 5, 42, data)
    check("Generate" in msg, "changing a data control shows 'press Generate'")
    check(A.dirty(60, 3, 0.8, "blobs", 5, 42, data) == "", "unchanged controls: no warning")

    # Export (with MIN cached only -> other 4 computed for the export)
    out = actions("btn-export", data, {"single|euclidean": cache["single|euclidean"]},
                  "single", "euclidean", kval=3)
    pngs, pdfs = list(tmp.glob("*.png")), list(tmp.glob("*.pdf"))
    check(len(pngs) == 1 and len(pdfs) == 1, f"Export wrote PNG + PDF to '{tmp}'")
    check(pngs[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and
          pdfs[0].read_bytes()[:5] == b"%PDF-", "files are a real PNG and PDF")
    check(out[7]["filename"].endswith(".png") and out[8]["filename"].endswith(".pdf"),
          "browser downloads (dcc.Download) for both files")
    check(len(out[1]) == 5 and "computed for export" in out[10],
          "export filled the 4 missing results into the cache")
    from PIL import Image  # matplotlib depends on pillow
    w, h = Image.open(pngs[0]).size
    check(w > 2000 and h > 800, f"export grid image is {w}x{h}px")


def test_distance_and_matrix():
    print("\n[5] Two-point distance and similarity matrix")
    import io
    import app as A
    from dash import no_update
    from scipy.cluster.hierarchy import dendrogram
    from sklearn.metrics.pairwise import cosine_similarity

    # slide 5: Euclidean similarity matrix of (0,0), (1,0), (2,2)
    P = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 2.0]])
    D = hc.pairwise_matrix(P, "euclidean")
    check(np.allclose(D, [[0, 1, np.sqrt(8)], [1, 0, np.sqrt(5)],
                          [np.sqrt(8), np.sqrt(5), 0]]),
          "slide-5 matrix for (0,0),(1,0),(2,2): [[0,1,√8],[1,0,√5],[√8,√5,0]]")
    check(np.allclose(hc.pairwise_matrix(P, "cityblock")[0], [0, 1, 4]),
          "Manhattan row of (0,0): 0, 1, 4")

    X, y = hc.generate_data(hc.DataParams(n=40, seed=8))
    for metric in hc.METRICS:
        D = hc.pairwise_matrix(X, metric)
        a, b = X[3], X[17]
        ref = {"euclidean": np.sqrt(((a - b) ** 2).sum()),
               "cityblock": np.abs(a - b).sum(),
               "cosine": 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))}[metric]
        d = hc.point_distance(X, 3, 17, metric)
        check(abs(d - ref) < 1e-12 and abs(D[3, 17] - ref) < 1e-12
              and np.allclose(D, D.T) and np.allclose(np.diag(D), 0),
              f"{hc.METRIC_LABEL[metric]:<9}: d(x3, x17) = {d:.4f} by hand, "
              "matrix symmetric, zero diagonal")
        check(hc.distance_steps(X, 3, 17, metric).split("(angle")[0].strip()
              .endswith(f"{d:.3f}"), f"{hc.METRIC_LABEL[metric]}: worked formula ends in d")
        S = hc.similarity_from_distance(D, metric)
        if metric == "cosine":
            check(np.allclose(S, cosine_similarity(X)), "cosine similarity == sklearn")
        else:
            check(np.allclose(S, 1 / (1 + D)) and np.allclose(np.diag(S), 1),
                  f"{hc.METRIC_LABEL[metric]} similarity = 1/(1+d), diagonal 1")

    Z = hc.compute_linkage(X, "average", "euclidean")
    check(list(hc.leaf_order(Z)) == dendrogram(Z, no_plot=True)["leaves"],
          "leaf order == scipy dendrogram leaves")
    for k in (2, 3, 5):
        blocks = hc.contiguous_blocks(hc.cut_k(Z, 40, k)[hc.leaf_order(Z)])
        assert len(blocks) == k
    check(True, "in leaf order, every K cut forms K contiguous diagonal blocks")

    # ---- the pick_points callback
    data = A.make_dataset(hc.DataParams(n=40, seed=8))
    clk = lambda i: {"points": [{"curveNumber": 0, "pointIndex": i, "customdata": i}]}

    def pick(trigger, click=None, a=None, b=None, on=("on",), pair=(None, None)):
        return call(A.pick_points, trigger, click, a, b, 0, data, list(on), list(pair))
    r = pick("scatter", clk(4))
    check(r[0] == [4, None] and r[1] == 4, "1st click -> A")
    r = pick("scatter", clk(9), pair=[4, None])
    check(r[0] == [4, 9] and (r[1], r[2]) == (4, 9), "2nd click -> B")
    r = pick("scatter", clk(11), pair=[4, 9])
    check(r[0] == [11, None], "3rd click starts a new pair")
    r = pick("scatter", clk(4), pair=[4, None])
    check(r[0] == [4, None], "clicking A again does not make B = A")
    r = pick("scatter", clk(4), on=())
    check(r[0] is no_update, "clicks are ignored when measuring is off")
    r = pick("pt-a", a=2, b=39, on=())
    check(r[0] == [2, 39] and r[3] == ["on"], "typed indices work and turn measuring on")
    r = pick("pt-a", a=2, b=40)
    check(r[0] == [2, None], "out-of-range index is ignored")
    check(pick("btn-clear-pair", pair=[1, 2])[0] == [None, None], "Clear resets A and B")
    check(pick("data", pair=[1, 2])[0] == [None, None], "new data resets A and B")

    # ---- overlay + readout
    cache = A.run_into_cache({}, A.unpack(data)[0], "single", "cityblock")
    sc, *_ = A.render(data, cache, "single", "cityblock", "final", 39, 3, [], ["on"], [3, 17])
    d = hc.point_distance(X, 3, 17, "cityblock")
    ann = " ".join(a.text for a in sc.layout.annotations)
    check(f"{d:.3f}" in ann and "Manhattan" in ann, f"scatter label 'd(A, B) = {d:.3f}'")
    path = [t for t in sc.data if t.mode == "lines"][0]
    check(len(path.x) == 3, "Manhattan is drawn as an L-shaped (axis-parallel) path")
    sc_off, *_ = A.render(data, cache, "single", "cityblock", "final", 39, 3, [], [], [3, 17])
    check(len(sc_off.data) == 1 and not sc_off.layout.annotations,
          "measuring off -> no overlay")
    sc_an, *_ = A.render(data, cache, "single", "cityblock", "animate", 12, 3, [], ["on"], [3, 17])
    orange = [t for t in sc_an.data if t.line.color == "#D55E00"]
    rings = [t for t in sc_an.data if np.isscalar(t.marker.size) and t.marker.size == 22]
    check(not orange and len(rings) == 2,
          "animating while measuring: merge rings kept, orange witness hidden")
    txt = A.measure_readout([3, 17], ["on"], "cosine", data)
    dc = hc.point_distance(X, 3, 17, "cosine")
    check(txt[0].children == "Cosine" and f"= {dc:.3f}" in txt[1].children
          and txt[1].children.startswith("d(A, B) = 1 − A·B"),
          "readout: one line 'd(A, B) = 1 − A·B / … = d' with the metric tag")
    eu = A.measure_readout([3, 17], ["on"], "euclidean", data)[1].children
    check(eu.startswith("d(A, B) = √((") and "-" not in eu,
          f"Euclidean readout on one line with real minus signs: '{eu}'")
    check("second point" in A.measure_readout([3, None], ["on"], "euclidean", data),
          "readout asks for B after A")

    # ---- matrix
    spec, view = A.compute_matrix(1, "euclidean", data)
    check(view == "matrix" and spec["metric"] == "euclidean", "Compute -> matrix view")
    check(A.right_panel("matrix")[0] == {"display": "none"} and
          A.right_panel("dendro")[1] == {"display": "none"}, "right panel switches")
    check(A.matrix_view("dendro", spec, "dist", "leaves", data, {}, "single",
                        "euclidean", 3, None, [])[0] is no_update,
          "hidden matrix is not recomputed")
    ca = A.run_into_cache({}, A.unpack(data)[0], "average", "euclidean")
    Za = A.get_Z(ca, "average", "euclidean")
    o = hc.leaf_order(Za)
    Dfull = hc.pairwise_matrix(X, "euclidean")
    fig, info = A.matrix_view("matrix", spec, "dist", "leaves", data, ca, "average",
                              "euclidean", 3, [3, 17], ["on"])
    z = np.asarray(fig.data[0].z)
    check(np.allclose(z, Dfull[np.ix_(o, o)]), "heatmap = distance matrix in leaf order")
    boxes = [sh for sh in fig.layout.shapes if sh.line.width == 2.5 and sh.line.color == "#000"]
    check(len(boxes) == 3, "K = 3 -> 3 cluster boxes on the diagonal")
    pos = {int(p): r for r, p in enumerate(o)}
    hl = [sh for sh in fig.layout.shapes if sh.line.width == 6]
    check(len(hl) == 2 and {(sh.y0 + .5, sh.x0 + .5) for sh in hl} ==
          {(pos[3], pos[17]), (pos[17], pos[3])}, "selected pair's two cells highlighted")
    check(fig.data[0].text is None, "n = 40: no numbers in cells")
    check("‖xi − xj‖" in info[0].children, "formula shown under the matrix")
    fig, info = A.matrix_view("matrix", spec, "sim", "index", data, ca, "average",
                              "euclidean", 3, None, [])
    check(np.allclose(np.asarray(fig.data[0].z), 1 / (1 + Dfull)) and
          "1 / (1 + D" in info[0].children and "do not define" in info[1].children,
          "Similarities, index order: 1/(1+d), formula + note on screen")
    fig, info = A.matrix_view("matrix", spec, "dist", "leaves", data, {}, "average",
                              "euclidean", 3, None, [])
    check(np.allclose(np.asarray(fig.data[0].z), Dfull) and "not run yet" in info[-1].children,
          "leaf order without a result -> index order + hint")
    fig, info = A.matrix_view("matrix", spec, "dist", "leaves", data, ca, "average",
                              "cosine", 3, None, [])
    check("now Cosine" in info[0].children, "metric changed after Compute -> warning")
    old = dict(spec, stamp="old")
    fig, _ = A.matrix_view("matrix", old, "dist", "leaves", data, ca, "average",
                           "euclidean", 3, None, [])
    check(fig.data == () and "Compute" in fig.layout.annotations[0].text,
          "matrix of old data is not shown after Generate")
    small = A.make_dataset(hc.DataParams(n=12, seed=1))
    sp2, _ = A.compute_matrix(1, "cosine", small)
    fig, _ = A.matrix_view("matrix", sp2, "sim", "index", small, {}, "single",
                           "cosine", 3, None, [])
    t = np.asarray(fig.data[0].text)
    check(t.shape == (12, 12) and t[0, 0] == "1.00", "n = 12: values printed in cells")
    # CSV
    text, name = A.matrix_csv(data, spec, "dist", "leaves", ca, "average")
    rows = text.strip().split("\n")
    hdr = [int(v) for v in rows[0].split(",")[1:]]
    body = np.array([[float(v) for v in r.split(",")[1:]] for r in rows[1:]])
    check(hdr == list(o) and np.allclose(body, Dfull[np.ix_(o, o)], rtol=1e-5)
          and name == "lec3_distance_matrix_euclidean_n40.csv",
          f"CSV ({name}) round-trips the displayed matrix")
    dl = call(A.download_csv, "btn-csv", 1, spec, "dist", "leaves", data, ca, "average")
    check(dl["filename"] == name and dl["content"].startswith("point,"),
          "CSV download (dcc.Download)")


def test_round3():
    print("\n[6] Cached pills, manual cluster centres, replay slider")
    import json
    from dataclasses import replace
    import app as A
    from dash import no_update

    # --- manual centres in the generator
    for shape in hc.SHAPES:
        p = hc.DataParams(n=90, k=3, shape=shape, seed=4)
        c = hc.auto_centers(p)
        X1, y1 = hc.generate_data(p)
        X2, y2 = hc.generate_data(replace(p, centers=c.tolist()))
        check(np.allclose(X1, X2) and np.array_equal(y1, y2),
              f"{shape:<8}: manual anchors at the Auto centres reproduce Auto's data")
        moved = c + np.array([[6.0, -4.0]] + [[0.0, 0.0]] * (len(c) - 1))
        X3, y3 = hc.generate_data(replace(p, centers=moved.tolist()))
        m0 = X3[y3 == 0].mean(axis=0)
        tol = 1e-9 if shape == "moons" else 0.9
        check(np.linalg.norm(m0 - moved[0]) < tol and np.allclose(X3[y3 == 1], X1[y1 == 1]),
              f"{shape:<8}: moving anchor 1 moves only cluster 1 (its mean is "
              f"{np.linalg.norm(m0 - moved[0]):.2f} from the anchor)")
    try:
        hc.generate_data(hc.DataParams(k=3, centers=[[0, 0]]))
        check(False, "wrong number of centres must fail")
    except ValueError:
        check(True, "wrong number of centres raises ValueError")

    # --- anchors store
    ua = A.update_anchors
    args = dict(n=60, spread=0.8, out=5, seed=42)
    def anchors(trigger, mode="manual", k=3, shape="blobs", relayout=None, cur=None):
        return call(ua, trigger, mode, k, shape, relayout, cur, args["n"],
                    args["spread"], args["out"], args["seed"])
    check(anchors("center-mode", mode="auto") is no_update, "Auto: anchors untouched")
    a3 = anchors("center-mode")
    auto3 = hc.auto_centers(hc.DataParams(seed=42)).round(4).tolist()
    check(a3 == auto3, "Manual: one anchor per cluster, starting at the Auto centres")
    a4 = anchors("n-clusters", k=4, cur=a3)
    check(len(a4) == 4 and a4[:3] == a3, "True clusters 3 → 4 keeps the 3 anchors, adds one")
    check(len(anchors("shape", shape="moons", cur=a3)) == 2, "Two moons → 2 anchors")
    drag = {"shapes[1].xanchor": 5.5, "shapes[1].yanchor": -2.25}
    a_d = anchors("scatter", relayout=drag, cur=a3)
    check(a_d[1] == [5.5, -2.25] and a_d[0] == a3[0] and a_d[2] == a3[2],
          "dragging anchor 2 (relayoutData shapes[1].xanchor/yanchor) moves only it")
    check(anchors("scatter", relayout={"xaxis.range[0]": 1}, cur=a3) is no_update,
          "zoom/pan relayout is ignored")

    # --- Generate with anchors, dirty flag
    d_auto = A.make_dataset(hc.DataParams(seed=42))
    check(A.dirty(60, 3, 0.8, "blobs", 5, 42, d_auto, "manual", a_d).startswith("⚠"),
          "moving an anchor marks the data as changed")
    out = call(A.actions, "btn-generate", 1, 1, 1, 1, 60, 3, 0.8, "blobs", 5, 42,
               d_auto, {"x": 1}, "single", "euclidean", "final", 3, "manual", a_d)
    d_man = out[0]
    check(d_man["params"]["centers"] == a_d and out[1] == {} and
          "manual centres" in d_man["desc"], "Generate (Manual): uses the anchors, clears cache")
    Xm, ym = A.unpack(d_man)
    check(np.linalg.norm(Xm[ym == 1].mean(axis=0) - [5.5, -2.25]) < 0.6,
          "cluster 2 of the new data sits at the dragged anchor")
    check(A.dirty(60, 3, 0.8, "blobs", 5, 42, d_man, "manual", a_d) == "",
          "after Generate: no 'changed' warning")
    check(A.dirty(60, 3, 0.8, "blobs", 5, 42, d_man, "auto", a_d).startswith("⚠"),
          "switching back to Auto marks the data as changed")
    out = call(A.actions, "btn-generate", 1, 1, 1, 1, 60, 3, 0.8, "blobs", 5, 42,
               d_man, {}, "single", "euclidean", "final", 3, "auto", a_d)
    check(out[0]["params"]["centers"] is None and out[0]["X"] == d_auto["X"],
          "Generate (Auto) uses the seed-based centres again")
    cache = A.run_into_cache({}, Xm, "single", "euclidean")
    sc, *_ = A.render(d_man, cache, "single", "euclidean", "final", 59, 3, [], [], None,
                      "manual", a_d)
    shp = [sh for sh in sc.layout.shapes if sh.type == "circle"]
    check(len(shp) == 3 and [shp[1].xanchor, shp[1].yanchor] == a_d[1]
          and [a.text for a in sc.layout.annotations] == ["<b>1</b>", "<b>2</b>", "<b>3</b>"],
          "Manual: 3 numbered, draggable anchor shapes drawn at the anchors")
    sc, *_ = A.render(d_man, cache, "single", "euclidean", "final", 59, 3, [], [], None,
                      "auto", a_d)
    check(not sc.layout.shapes, "Auto: no anchors drawn")
    check("Anchor = ring centre" in A.center_hint("manual", "circles") and
          A.center_hint("auto", "blobs") == "", "centre hint per shape, only in Manual")

    # --- clickable cached pills
    r = A.render(d_man, cache, "complete", "euclidean", "final", 59, 3, [])
    pills = r[4][1:]
    check(pills[0].disabled is False and all(pp.disabled for pp in pills[1:])
          and pills[0].id == {"type": "pill", "method": "single"},
          "only cached pills are enabled buttons")
    check("current" in pills[1].className and "on" not in pills[1].className.split(),
          "current method's pill outlined even when not cached")
    pid = json.dumps({"method": "single", "type": "pill"}, separators=(",", ":"))
    res = call(A.pill_click, pid, [1, None, None, None, None])
    check(res == ("single", "final", False), "clicking the cached MIN pill → linkage MIN, Final result")
    from dash._callback_context import context_value
    from dash._utils import AttributeDict
    def redraw():
        context_value.set(AttributeDict(triggered_inputs=[
            {"prop_id": f"{pid}.n_clicks", "value": None}]))
        return A.pill_click([None] * 5)
    check(copy_context().run(redraw)[0] is no_update, "redrawn pills (n_clicks None) do nothing")
    opts, note, f = A.linkage_ui("ward")
    check(len(f) == 3 and f[0].children == "Ward:" and "SSE(Ci ∪ Cj)" in f[1].children,
          "linkage formula as one line: name · formula · in words")

    # --- replay slider
    rs = A.replay_slider
    d60 = d_auto
    o = call(rs, "scrub", 17, 3, "animate", d60)
    check(o[0] == 17 and o[1] is False and o[3] == 59 and o[5] is False,
          "dragging the replay slider → step 17, playback paused")
    o = call(rs, "scrub", 17, 59, "final", d60)
    check(o[0] is no_update and o[5] is True, "Final result: replay slider disabled")
    o = call(rs, "step", 17, 42, "animate", d60)
    check(o[2] == 42 and o[0] is no_update, "slider follows the step counter (autoplay / ◀ ▶|)")
    check(A.scrub_marks(59) == {0: "0", 10: "10", 20: "20", 30: "30", 40: "40",
                                50: "50", 59: "59"}, "replay marks 0,10,…,50,59")


def test_multiuser_guards():
    print("\n[7] Multi-user / public-host guards")
    import app as A
    from dash import no_update

    p = hc.clamp_params(hc.DataParams(n=5000, k=99, spread=-3, outlier_pct=80,
                                      seed=-1, shape="nope"))
    check((p.n, p.k, p.spread, p.outlier_pct, p.seed, p.shape) ==
          (300, 6, 0.1, 20.0, 0, "blobs"),
          "clamp_params: all fields clamped to the UI ranges")

    # wild callback inputs (as if a client bypassed the sliders)
    out = call(A.actions, "btn-generate", 1, 1, 1, 1,
               9999, 99, 9.0, "evil", 100, -12,
               None, {}, "single", "euclidean", "final", 3)
    d = out[0]
    pr = d["params"]
    check(len(d["X"]) == 300 and pr["n"] == 300 and pr["k"] == 6
          and pr["shape"] == "blobs" and pr["seed"] == 0
          and pr["outlier_pct"] == 20 and pr["spread"] == 2.5,
          "Generate with out-of-range inputs is clamped server-side")

    check(A.safe_data({"X": [[0, 0]] * 301, "y": [0] * 301}) is None,
          "safe_data rejects n > 300")
    check(A.safe_data({"X": [[0, 0], [1, 1]], "y": [0, 1]}) is not None,
          "safe_data accepts a tiny valid set")
    check(A.safe_data({"X": [[0, 0], [float("nan"), 1]], "y": [0, 1]}) is None,
          "safe_data rejects non-finite coordinates")
    check(A.get_Z({"single|euclidean": [[1, 2]]}, "single", "euclidean") is None,
          "get_Z rejects a malformed cache entry")

    tmp = Path(tempfile.mkdtemp(prefix="lec3 public "))
    prev_dir, prev_mode = A.EXPORT_DIR, A.PUBLIC_MODE
    A.EXPORT_DIR = tmp
    A.PUBLIC_MODE = True
    try:
        data = A.make_dataset(hc.DataParams(n=20, seed=1))
        out = call(A.actions, "btn-export", 1, 1, 1, 1,
                   20, 3, 0.8, "blobs", 5, 1,
                   data, {}, "single", "euclidean", "final", 3)
        check(list(tmp.iterdir()) == [],
              "PUBLIC_MODE: export does not write to disk")
        check(out[7]["filename"].endswith(".png") and
              out[8]["filename"].endswith(".pdf"),
              "PUBLIC_MODE: browser downloads are still offered")
        check("Downloaded" in out[10] and "exports/" not in out[10],
              "PUBLIC_MODE: message mentions download, not exports/")
        check(len(out[1]) == 5, "PUBLIC_MODE: export still fills the 5-method cache")
    finally:
        A.EXPORT_DIR = prev_dir
        A.PUBLIC_MODE = prev_mode

    check(A.server is A.app.server, "server = app.server (gunicorn entry point)")


def test_presets():
    print("\n[8] Prepared teaching presets")
    import app as A
    from dash import no_update
    from scipy.cluster.hierarchy import fcluster, linkage as sp_linkage

    try:
        hc.generate_preset("no-such-preset")
        check(False, "unknown preset must fail")
    except ValueError:
        check(True, "unknown preset id raises ValueError")

    # Same seed / same call -> identical coordinates, and every claim holds.
    cases = [("chaining", None), ("outliers", None),
             ("shape", "elongated"), ("shape", "moons"),
             ("spread", None), ("inversion", None)]
    for pid, variant in cases:
        X, y, meta = hc.generate_preset(pid, variant)
        X2, y2, meta2 = hc.generate_preset(pid, variant)
        check(np.array_equal(X, X2) and np.array_equal(y, y2),
              f"{pid}{'' if not variant else ' / ' + variant}: reproducible")
        check(X.ndim == 2 and X.shape[1] == 2 and len(y) == len(X)
              and np.isfinite(X).all() and 2 <= len(X) <= hc.N_MAX,
              f"{pid}: finite 2-D points, n={len(X)} within caps")
        check(meta["note"].startswith("What to look for:"),
              f"{pid}: on-screen note starts with 'What to look for:'")
        check(meta["method"] in hc.LINKAGES and 1 <= meta["k"] <= len(X),
              f"{pid}: suggested method {meta['method']} and K={meta['k']}")
        k = int(meta["k"])
        core = np.asarray(meta["core"], bool)
        check(core.shape == y.shape and core.any(),
              f"{pid}: core mask covers at least one point")
        scores_all, scores_core = {}, {}
        for m in hc.LINKAGES:
            Z = hc.compute_linkage(X, m, "euclidean")
            check(np.allclose(Z, sp_linkage(X, method=m)),
                  f"{pid} {hc.LINKAGE_SHORT[m]}: identical to scipy.linkage")
            lab = hc.cut_k(Z, len(X), k)
            if not hc.has_inversion(Z):
                ref = fcluster(Z, k, criterion="maxclust")
                if len(np.unique(ref)) == k:
                    check(adjusted_rand_score(ref, lab) == 1.0,
                          f"{pid} {hc.LINKAGE_SHORT[m]} K={k}: cut_k == fcluster")
            scores_all[m] = hc.ari(y, lab)
            scores_core[m] = hc.ari(y[core], lab[core])

        if pid == "chaining":
            check(scores_core["single"] < 0.2,
                  f"chaining: MIN core ARI is low ({scores_core['single']:+.3f}) "
                  "— it fused the blobs")
            for m in ("complete", "average", "ward"):
                check(scores_core[m] > 0.9,
                      f"chaining: {hc.LINKAGE_SHORT[m]} core ARI "
                      f"{scores_core[m]:+.3f} splits the blobs")
        elif pid == "outliers":
            check(scores_core["complete"] < 0.2 and scores_all["complete"] < 0.3,
                  f"outliers K=2: MAX fails (core ARI {scores_core['complete']:+.3f}, "
                  f"all-point ARI {scores_all['complete']:+.3f})")
            for m in ("average", "ward"):
                check(scores_core[m] > 0.9 and scores_all[m] > 0.8,
                      f"outliers K=2: {hc.LINKAGE_SHORT[m]} recovers the "
                      f"two clusters (core ARI {scores_core[m]:+.3f})")
            # K = 3: MAX recovers the two inlier clusters and gives the
            # outliers a cluster of their own.
            Zmax = hc.compute_linkage(X, "complete", "euclidean")
            lab3 = hc.cut_k(Zmax, len(X), 3)
            check(hc.ari(y[core], lab3[core]) > 0.9,
                  "outliers K=3: MAX recovers the two compact clusters")
            own = False
            for c in np.unique(lab3):
                members = y[lab3 == c]
                if len(members) and np.all(members == hc.OUTLIER_LABEL):
                    own = True
            check(own, "outliers K=3: MAX gives the outliers their own cluster")
        elif pid == "shape":
            tag = variant
            check(scores_all["single"] > 0.95,
                  f"shape/{tag}: MIN recovers each shape "
                  f"(ARI {scores_all['single']:+.3f})")
            for m in ("complete", "average", "ward"):
                check(scores_all[m] < 0.45,
                      f"shape/{tag}: {hc.LINKAGE_SHORT[m]} cuts across "
                      f"(ARI {scores_all[m]:+.3f})")
        elif pid == "spread":
            check(scores_all["complete"] < 0.45,
                  f"spread: MAX breaks the wide cluster "
                  f"(ARI {scores_all['complete']:+.3f})")
            check(scores_all["ward"] < 0.5,
                  f"spread: Ward also splits the wide cluster "
                  f"(ARI {scores_all['ward']:+.3f})")
            check(scores_all["average"] > 0.9
                  and scores_all["average"] > scores_all["complete"]
                  and scores_all["average"] > scores_all["ward"],
                  f"spread: Group Average keeps both clusters "
                  f"(ARI {scores_all['average']:+.3f}), between / above MAX and Ward")
        elif pid == "inversion":
            Zc = hc.compute_linkage(X, "centroid", "euclidean")
            h = hc.display_heights(Zc, "centroid")
            check(hc.has_inversion(Zc),
                  "inversion: Centroid dendrogram is non-monotone")
            check(h[-1] < h[-2] - 1e-9,
                  f"inversion: last Centroid merge {h[-1]:.4f} is lower "
                  f"than the previous {h[-2]:.4f}")
            # The exact lecture-demo heights (pairs at 0.2, then 7.049, 6.843).
            check(np.allclose(h[:3], 0.2) and abs(h[3] - 7.0491) < 1e-3
                  and abs(h[4] - 6.8427) < 1e-3,
                  "inversion: merge heights match the slide-12 example")
            check(hc.cut_height(Zc, "centroid", len(X), 2) is None,
                  "inversion: no clean horizontal cut at K=2")
            for m in ("single", "complete", "average", "ward"):
                Zm = hc.compute_linkage(X, m, "euclidean")
                check(not hc.has_inversion(Zm),
                      f"inversion: {hc.LINKAGE_SHORT[m]} is monotone")

    # The inversion coordinates are the ones used on the lecture slides /
    # in the lecture demo (three tight pairs L, R, T).
    check(np.allclose(hc.generate_preset("inversion")[0], hc.INVERSION_POINTS),
          "inversion points are the lecture-demo L, R, T pairs")

    # Dash loader
    A.PUBLIC_MODE = False
    out = call(A.load_preset, "preset", "chaining", "elongated")
    data, cache = out[0], out[1]
    check(len(data["X"]) == 72 and data.get("preset") == "chaining"
          and cache == {} and out[2] == 0 and out[3] is False,
          "load Chaining: fixed data, cache cleared, animation reset")
    check(out[4] == 2 and out[13] == "single" and out[14] == "euclidean"
          and out[15] == "auto" and out[16] is None,
          "load Chaining: suggested K=2, linkage MIN, Euclidean, Auto centres")
    check(out[7] == 72 and out[8] == 2, "load Chaining: sliders follow n and true k")

    out_c = call(A.load_preset, "preset", "custom", "elongated")
    check(all(v is no_update for v in out_c),
          "load Custom: current data is left alone")

    out_m = call(A.load_preset, "preset", "shape", "moons")
    out_e = call(A.load_preset, "preset", "shape", "elongated")
    check(out_m[0]["X"] != out_e[0]["X"] and out_m[0].get("variant") == "moons"
          and out_e[0].get("variant") == "elongated" and out_m[13] == "single",
          "Shape variant: Two moons and Elongated load different fixed data")

    out_i = call(A.load_preset, "preset", "inversion", "elongated")
    check(len(out_i[0]["X"]) == 6 and out_i[4] == 2
          and out_i[13] == "centroid" and out_i[1] == {},
          "load Inversion: 6 slide points, K=2, Centroid, cache cleared")
    # Status is two short lines so it does not run off a 1024px-wide window.
    cache_i = call(A.actions, "btn-runall", 1, 1, 1, 1,
                   6, 3, 0.0, "blobs", 0, 0,
                   out_i[0], {}, "centroid", "euclidean", "final", 2)[1]
    _, _, st_k2, *_ = A.build_view(out_i[0], cache_i, "centroid", "euclidean",
                                  "final", 5, 2, [])
    check(st_k2.startswith("Final result · 5 merges · cut at K = 2")
          and st_k2.endswith("Inversion: no clean cut line (K taken by merge order)")
          and "dendrogram heights are not monotone" not in st_k2
          and len(st_k2.splitlines()) == 2,
          "inversion K=2 status is two short lines (no overflow sentence)")
    _, _, st_k3, *_ = A.build_view(out_i[0], cache_i, "centroid", "euclidean",
                                  "final", 5, 3, [])
    check(st_k3.startswith("Final result · 5 merges · cut at K = 3")
          and st_k3.endswith("Inversion: heights are not monotone")
          and len(st_k3.splitlines()) == 2,
          "inversion K=3 status notes non-monotone heights on a second line")
    _, _, st_max, *_ = A.build_view(out_i[0], cache_i, "complete", "euclidean",
                                   "final", 5, 2, [])
    check(st_max == "Final result · 5 merges · cut at K = 2",
          "MAX on the inversion points (monotone) has a one-line status")

    check(A.custom_after_generate(1) == "custom",
          "Generate data switches the picker back to Custom")

    note, style = A.preset_note_ui("outliers", "elongated")
    check(note.startswith("What to look for:") and "K = 3" in note
          and style.get("display") == "none",
          "Outliers note mentions K = 3; the shape-variant toggle is hidden")
    note_s, style_s = A.preset_note_ui("shape", "moons")
    check("moon" in note_s.lower() and style_s.get("display") == "block",
          "Shape + Two moons: moons note, variant toggle visible")
    note_c, _ = A.preset_note_ui("custom", "elongated")
    check(note_c == "", "Custom: no on-screen note")

    # Loading a preset does not write exports even if PUBLIC_MODE is on,
    # and the subsequent Generate path still works.
    prev = A.PUBLIC_MODE
    A.PUBLIC_MODE = True
    try:
        d = out[0]
        gen = call(A.actions, "btn-generate", 1, 1, 1, 1,
                   60, 3, 0.8, "blobs", 5, 42,
                   d, {"stale": 1}, "single", "euclidean", "final", 2)
        check(len(gen[0]["X"]) == 60 and gen[1] == {}
              and "preset" not in gen[0],
              "PUBLIC_MODE: Generate after a preset makes ordinary data "
              "and clears the cache")
    finally:
        A.PUBLIC_MODE = prev

def test_silhouette():
    print("\n[9] Silhouette coefficient vs the textbook formula and sklearn")
    # Hand-worked 3-point example: A=(0,0), B=(0,1), C=(10,0);
    # clusters {A,B} and {C} (a singleton).
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0]])
    lab = np.array([0, 0, 1])
    d_ab, d_ac, d_bc = 1.0, 10.0, float(np.hypot(10.0, 1.0))
    sA = (d_ac - d_ab) / d_ac          # a=1, b=10
    sB = (d_bc - d_ab) / d_bc          # a=1, b=hypot(10,1)
    sC = 0.0                           # singleton
    got = hc.silhouette_samples(X, lab, "euclidean")
    check(got is not None and np.allclose(got, [sA, sB, sC], atol=1e-12),
          f"3-point hand formula: s = ({sA:.6f}, {sB:.6f}, {sC:.1f})")
    check(abs(hc.silhouette_score(X, lab, "euclidean")
              - (sA + sB + sC) / 3) < 1e-12,
          "overall score is the mean of s_i")
    parts = hc.silhouette_parts(X, lab, "euclidean")
    check(parts is not None, "silhouette_parts returns (s, a, b)")
    s_p, a_p, b_p = parts
    check(np.allclose(s_p, got, atol=1e-12)
          and np.allclose(a_p[:2], [d_ab, d_ab], atol=1e-12)
          and np.isnan(a_p[2])
          and np.allclose(b_p, [d_ac, d_bc, (d_ac + d_bc) / 2], atol=1e-12),
          "silhouette_parts: a_i and b_i match the hand distances "
          "(a_C is nan for the singleton)")
    check(hc.silhouette_parts(X, np.array([0, 0, 0]), "euclidean") is None,
          "silhouette_parts is undefined for K = 1")

    # Undefined cases
    check(hc.silhouette_samples(X, np.array([0, 0, 0]), "euclidean") is None
          and hc.silhouette_score(X, np.array([0, 0, 0])) is None,
          "K = 1 is undefined (returns None)")
    check(hc.silhouette_samples(X, np.array([0, 1, 2]), "euclidean") is None,
          "K = n (all singletons) is undefined")
    check(not hc.silhouette_defined(np.array([0, 1])),
          "n = 2 can never have a defined silhouette")
    # A two-cluster partition of four points, one of them a singleton: s=0
    X4 = np.array([[0.0, 0.0], [0.0, 0.2], [0.1, 0.0], [8.0, 0.0]])
    lab4 = np.array([0, 0, 0, 1])
    s4 = hc.silhouette_samples(X4, lab4, "euclidean")
    check(s4 is not None and abs(s4[3]) < 1e-12,
          "singleton inside a valid partition has s_i = 0")

    # Agreement with sklearn on several datasets, metrics and linkages
    import app as A
    cases = [
        (hc.DataParams(n=60, k=3, spread=0.7, shape="blobs",
                       outlier_pct=0.0, seed=42), "blobs n=60"),
        (hc.DataParams(n=80, k=4, spread=0.5, shape="aniso",
                       outlier_pct=0.0, seed=7), "aniso n=80"),
        (hc.DataParams(n=50, k=2, spread=0.4, shape="moons",
                       outlier_pct=0.0, seed=1), "moons n=50"),
    ]
    metrics = ["euclidean", "cityblock", "cosine"]
    methods = ["single", "complete", "average", "ward"]
    for params, tag in cases:
        X, y = hc.generate_data(params)
        for method in methods:
            Z = hc.compute_linkage(X, method, "euclidean")
            n = len(X)
            for k in (2, 3, min(5, n - 1)):
                lab = hc.cut_k(Z, n, k)
                ours = hc.silhouette_samples(X, lab, "euclidean")
                score = hc.silhouette_score(X, lab, "euclidean")
                ref_s = sk_sil_samples(X, lab, metric="euclidean")
                ref = sk_sil_score(X, lab, metric="euclidean")
                check(ours is not None and np.allclose(ours, ref_s, atol=1e-10),
                      f"{tag} {method} K={k}: samples == sklearn")
                check(abs(score - ref) < 1e-10,
                      f"{tag} {method} K={k}: score {score:.4f} == sklearn")
        # cityblock and cosine on a final average-link cut
        Z = hc.compute_linkage(X, "average", "euclidean")
        lab = hc.cut_k(Z, len(X), 2)
        for metric in metrics:
            ours = hc.silhouette_samples(X, lab, metric)
            ref_s = sk_sil_samples(X, lab, metric=metric)
            check(ours is not None and np.allclose(ours, ref_s, atol=1e-9,
                                                   rtol=1e-9),
                  f"{tag} average K=2, {metric}: samples == sklearn")

    # Prepared examples: score is defined at the default K and matches sklearn
    for pid in hc.PRESET_IDS:
        variant = "elongated" if pid == "shape" else None
        X, y, meta = hc.generate_preset(pid, variant)
        k = int(meta["k"])
        method = meta["method"]
        Z = hc.compute_linkage(X, method, "euclidean")
        lab = hc.cut_k(Z, len(X), k)
        score = hc.silhouette_score(X, lab, "euclidean")
        ref = sk_sil_score(X, lab, metric="euclidean")
        check(score is not None and abs(score - ref) < 1e-10,
              f"preset {pid} {hc.LINKAGE_SHORT[method]} K={k}: "
              f"s = {score:.3f} == sklearn")

    # GUI captions: defined at a mid K, undefined at the extremes
    data = A.make_dataset(hc.DataParams(n=40, k=3, spread=0.6, shape="blobs",
                                        outlier_pct=0.0, seed=3))
    cache = A.run_into_cache({}, np.asarray(data["X"]), "average", "euclidean")
    *_, ari_txt, sil_txt, sil_fig = A.build_view(
        data, cache, "average", "euclidean", "final", 39, 3, False)
    X, y = A.unpack(data)
    Z = A.get_Z(cache, "average", "euclidean")
    lab = hc.color_labels(Z, 40, 3, y)
    ref = hc.silhouette_score(X, lab, "euclidean")
    check(sil_txt == f"silhouette (K = 3) = {ref:.3f}",
          f"final caption is '{sil_txt}'")
    check(ari_txt == f"ARI (K = 3) = {hc.ari(y, lab):.3f}",
          "ARI caption is unchanged")
    check(any(t.type == "bar" for t in sil_fig.data),
          "silhouette figure is a bar chart at a valid K")
    *_, sil_txt1, sil_fig1 = A.build_view(
        data, cache, "average", "euclidean", "final", 39, 1, False)
    check(sil_txt1 == "silhouette: undefined (K = 1)"
          and not sil_fig1.data,
          "K = 1 shows a friendly undefined message (no bars)")
    *_, sil_txtn, _ = A.build_view(
        data, cache, "average", "euclidean", "final", 39, 40, False)
    check(sil_txtn == "silhouette: undefined (K = n)",
          "K = n shows a friendly undefined message")
    *_, sil_a0, _ = A.build_view(
        data, cache, "average", "euclidean", "animate", 0, 3, False)
    check(sil_a0 == "silhouette: undefined (every point is its own cluster)",
          "animation step 0 (n clusters) is undefined")
    *_, sil_alast, _ = A.build_view(
        data, cache, "average", "euclidean", "animate", 39, 3, False)
    check(sil_alast == "silhouette: undefined (1 cluster)",
          "animation last merge (1 cluster) is undefined")
    mid = 40 - 4
    *_, sil_amid, sil_figm = A.build_view(
        data, cache, "average", "euclidean", "animate", mid, 3, False)
    owner = hc.labels_after(Z, 40, mid)
    refm = hc.silhouette_score(X, owner, "euclidean")
    check(sil_amid == f"silhouette (4 clusters) = {refm:.3f}"
          and any(t.type == "bar" for t in sil_figm.data),
          f"animation mid-step caption is '{sil_amid}'")
    # render still returns badges at [4] and the Run label at [5]
    r = A.render(data, cache, "average", "euclidean", "final", 39, 3, [])
    check(r[5] == "↻ Rerun" and r[6] == sil_txt and r[7].data,
          "render keeps badges/Run in place and appends silhouette")
    hide, show = {"display": "none"}, {}
    styles = A.right_panel("sil")
    check(styles == (hide, hide, hide, show, show),
          "right-panel Silhouette view shows the plot and the formula")
    styles = A.right_panel("dendro")
    check(styles == (show, hide, hide, hide, hide),
          "Dendrogram view hides the silhouette plot")
    styles = A.right_panel("matrix")
    check(styles == (hide, show, show, hide, hide),
          "Similarity-matrix view still hides the dendrogram")

    # Rousseeuw-style plot: cluster-mean lines, overall mean, hover, highlight
    bar = next(tr for tr in sil_fig.data if tr.type == "bar")
    names = [tr.name for tr in sil_fig.data if tr.name]
    check("cluster coefficient (one cluster)" in names
          and "clustering coefficient (all points)" in names,
          "legend names the cluster and clustering coefficients")
    check((sil_fig.layout.xaxis.title.text or "").startswith("s of each point"),
          "x-axis title is 's of each point'")
    red_shapes = [sh for sh in (sil_fig.layout.shapes or [])
                  if sh.line and sh.line.dash == "dash"
                  and str(sh.line.color).upper() == A.CLUSTER_COEFF_COLOR.upper()]
    check(len(red_shapes) == 3,
          f"one red dashed cluster-coefficient line per cluster "
          f"(got {len(red_shapes)})")
    hover0 = bar.hovertext[0] if bar.hovertext is not None else ""
    check("a(i) =" in hover0 and "b(i) =" in hover0 and "s =" in hover0
          and "point " in hover0 and "cluster " in hover0,
          "bar hover lists point, cluster, a(i), b(i) and s")
    check(bar.customdata is not None and len(bar.customdata) == 40,
          "bars carry the point index as customdata")
    # A known singleton in the 3-point figure
    X3 = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0]])
    lab3 = np.array([0, 0, 1])
    fig3 = A.silhouette_figure(X3, lab3, lab3, "euclidean", "t")
    bar3 = next(tr for tr in fig3.data if tr.type == "bar")
    texts = list(bar3.hovertext)
    check(any("singleton" in h for h in texts),
          "a singleton's hover marks a(i) as undefined")
    # Hovering a bar rings that point on the scatter; unhover clears it
    sc = A.render(data, cache, "average", "euclidean", "final", 39, 3, [])[0]
    pid = int(np.asarray(bar.customdata).reshape(-1)[0])
    hovered = A.apply_sil_hover(sc, {"points": [{"customdata": pid}]})
    rings = [tr for tr in hovered.data if tr.name == A.SIL_HOVER_NAME]
    check(len(rings) == 1 and abs(float(rings[0].x[0]) - float(X[pid, 0])) < 1e-9
          and abs(float(rings[0].y[0]) - float(X[pid, 1])) < 1e-9,
          f"hovering bar for point {pid} rings it on the scatter plot")
    cleared = A.apply_sil_hover(hovered, None)
    check(all(tr.name != A.SIL_HOVER_NAME for tr in cleared.data),
          "unhover removes the silhouette highlight")
    # layout exposes the on-slide caption
    def _ids(node, out=None):
        out = [] if out is None else out
        cid = getattr(node, "id", None)
        if cid:
            out.append(cid)
        children = getattr(node, "children", None)
        if children is None:
            return out
        if not isinstance(children, (list, tuple)):
            children = [children]
        for ch in children:
            _ids(ch, out)
        return out
    layout = A.app.layout() if callable(A.app.layout) else A.app.layout
    ids = _ids(layout)
    check("sil-caption" in ids and "sil-legend" in ids
          and "sil-graph" in ids and "sil" in ids,
          "layout includes sil-caption, sil-legend, sil-graph and the score id")


def _walk(node, out=None):
    out = [] if out is None else out
    out.append(node)
    children = getattr(node, "children", None)
    if children is not None:
        if not isinstance(children, (list, tuple)):
            children = [children]
        for ch in children:
            _walk(ch, out)
    return out


def _text(node):
    c = getattr(node, "children", None)
    if isinstance(c, str):
        return c
    if isinstance(c, (list, tuple)):
        return " ".join(_text(x) for x in c)
    return _text(c) if c is not None else ""


def test_calm_layout():
    """Redesign: tabs for settings, progressive disclosure, nothing lost."""
    import app as A
    layout = A.app.layout() if callable(A.app.layout) else A.app.layout
    nodes = _walk(layout)
    by_id = {getattr(n, "id", None): n for n in nodes if getattr(n, "id", None)}
    # 1. every control the callbacks / lecture notes rely on is still there
    must_have = """preset shape-variant preset-note n-points n-clusters spread shape
        outliers seed seed-random center-mode center-hint btn-generate data-dirty
        data-desc linkage metric metric-note btn-run btn-runall badges mode btn-reset
        btn-back btn-play btn-fwd speed scrub formula status right-view btn-matrix
        mat-values mat-order btn-csv matrix-info matrix-graph dendro scatter sil-bar
        sil-legend sil-caption sil-graph k truth ari sil btn-export measure pt-a pt-b
        btn-clear-pair measure-readout export-msg export-preview""".split()
    missing = [i for i in must_have if i not in by_id]
    check(not missing, f"redesign keeps every component id (missing: {missing})")
    # 2. settings live in three tabs; only Data shows first
    tab = by_id["side-tab"]
    check([o["value"] for o in tab.options] == ["data", "cluster", "tools"]
          and tab.value == "data", "sidebar tabs: Data / Clustering / Tools, Data first")
    check(A.side_tabs("data") == ({}, {"display": "none"}, {"display": "none"}),
          "Data tab shows only the data pane")
    check(A.side_tabs("cluster") == ({"display": "none"}, {}, {"display": "none"}),
          "Clustering tab shows only the clustering pane")
    check(A.side_tabs("tools") == ({"display": "none"}, {"display": "none"}, {}),
          "Tools tab shows only the tools pane")
    check(by_id["tab-cluster"].style == {"display": "none"}
          and by_id["tab-tools"].style == {"display": "none"},
          "Clustering and Tools panes start hidden")

    def inside(container_id, cid):
        return any(getattr(n, "id", None) == cid for n in _walk(by_id[container_id]))

    # 3. essentials are in the open, advanced things are inside <details>
    dets = [n for n in nodes if type(n).__name__ == "Details"]
    check(all(not d.open for d in dets), "every Advanced / What-is-this section starts collapsed")

    def in_details(cid):
        return any(any(getattr(n, "id", None) == cid for n in _walk(d)) for d in dets)

    for cid in ("spread", "shape", "outliers", "seed", "center-mode", "metric",
                "btn-runall", "badges", "mode", "btn-reset", "btn-back", "btn-fwd",
                "speed", "scrub", "formula", "sil-caption"):
        check(in_details(cid), f"'{cid}' sits behind an Advanced / What-is-this fold")
    for cid in ("preset", "n-points", "n-clusters", "btn-generate", "linkage",
                "btn-run", "btn-play", "k", "scatter", "dendro", "right-view",
                "sil-legend", "ari", "sil"):
        check(not in_details(cid), f"essential '{cid}' is visible without opening anything")
    check(inside("tab-tools", "measure") and inside("tab-tools", "truth")
          and inside("tab-tools", "btn-export"),
          "Tools tab holds measure distance, true labels and export")
    check(inside("tab-cluster", "linkage") and inside("tab-cluster", "metric"),
          "Clustering tab holds cluster distance and point metric")
    check(inside("tab-data", "btn-generate") and inside("tab-data", "seed"),
          "Data tab holds generate and the seed")
    # 4. right panel is a tab bar
    rv = by_id["right-view"]
    check([o["value"] for o in rv.options] == ["dendro", "matrix", "sil"]
          and "tabbar" in rv.className, "right panel is a Dendrogram / Matrix / Silhouette tab bar")
    # 5. labels the student announcement refers to are unchanged
    texts = " ".join(_text(n) for n in nodes)
    texts += " " + " ".join(_text(o["label"]) for o in by_id["preset"].options)
    for label in ("Prepared examples", "Custom", "Play",
                  "K: cut the dendrogram into K clusters"):
        check(label in texts, f"announcement label still present: {label!r}")
    check(A.hc.PRESET_META and "What to look for" in (A.hc.preset_note("outliers") or ""),
          "'What to look for' note text unchanged")
    css = (Path(A.__file__).parent / "assets" / "style.css").read_text()
    check("#009E73" not in css and "#FFF6D8" not in css,
          "no saturated green badges or yellow banner left in the stylesheet")


if __name__ == "__main__":
    test_data_generation()
    test_linkage_against_slides_and_scipy()
    test_cut_and_ari()
    test_callbacks()
    test_distance_and_matrix()
    test_round3()
    test_multiuser_guards()
    test_presets()
    test_silhouette()
    test_calm_layout()
    print(f"\nALL {N_CHECKS} CHECKS PASSED")
