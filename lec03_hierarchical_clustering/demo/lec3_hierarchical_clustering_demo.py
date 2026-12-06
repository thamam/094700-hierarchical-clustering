#!/usr/bin/env python3
"""
Lecture 3 demo — Hierarchical Clustering
Course: 094700 Introduction to Data Science and Engineering, Technion
Lecturer: Dr. Tomer Harari Hamam
Winter 2026
Based on: Introduction to Data Mining, Tan, Steinbach and Kumar

This script walks through every idea taught in Lecture 3, in slide order,
with a from-scratch (naive) agglomerative implementation, comparisons to
scipy and scikit-learn, and figures that recreate the lecture examples.

Requires: numpy, scipy, scikit-learn, matplotlib

    make run                                            # recommended
    python lec3_hierarchical_clustering_demo.py
    python lec3_hierarchical_clustering_demo.py --show      # also open windows
    python lec3_hierarchical_clustering_demo.py --outdir DIR
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

# Headless-safe unless the user asked to see the windows.
if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_samples as sk_sil_samples,
    silhouette_score as sk_sil_score,
)

# ---------------------------------------------------------------------------
# Global setup
# ---------------------------------------------------------------------------

SEED = 42
RNG = np.random.default_rng(SEED)
np.random.seed(SEED)

SLIDE_ORANGE = "#E87722"
CLUSTER_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd",
                  "#8c564b", "#e377c2", "#17becf", "#7f7f7f"]
# Okabe–Ito (colorblind-safe); used by the silhouette figures.
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
             "#D55E00", "#000000"]

# ---------------------------------------------------------------------------
# Lecture data
# ---------------------------------------------------------------------------

# Slide 3 — 2-D grid example. Coordinates are read off the lecture grid
# (integer coordinates; the single-link heights 1, 2, 3, 4, 5, 6 match the
# dendrogram on the slide exactly).
GRID_LABELS = np.array(["A", "B", "C", "D", "E", "F", "G"])
GRID_POINTS = np.array([
    [0.0, 1.0],   # A
    [1.0, 1.0],   # B
    [1.0, 11.0],  # C
    [4.0, 11.0],  # D
    [4.0, 9.0],   # E
    [7.0, 5.0],   # F
    [7.0, 1.0],   # G
], dtype=float)

# Slide 5 — three-point Euclidean example used to introduce the proximity
# matrix and the single-link update.
THREE_LABELS = np.array(["(0,0)", "(1,0)", "(2,2)"])
THREE_POINTS = np.array([
    [0.0, 0.0],
    [1.0, 0.0],
    [2.0, 2.0],
], dtype=float)

# Slides 7, 9, 11 — six-point worked example. The lecture gives a proximity
# matrix, not coordinates.  Point ids are 1..6 as on the slides.
SIX_LABELS = np.array(["1", "2", "3", "4", "5", "6"])
SIX_D = np.array([
    #     1     2     3     4     5     6
    [0.00, 0.24, 0.22, 0.37, 0.34, 0.23],  # 1
    [0.24, 0.00, 0.15, 0.20, 0.14, 0.25],  # 2
    [0.22, 0.15, 0.00, 0.15, 0.28, 0.11],  # 3
    [0.37, 0.20, 0.15, 0.00, 0.29, 0.22],  # 4
    [0.34, 0.14, 0.28, 0.29, 0.00, 0.39],  # 5
    [0.23, 0.25, 0.11, 0.22, 0.39, 0.00],  # 6
], dtype=float)

# Expected merges from the worked examples on slides 7, 9 and 11
# (cluster labels are 1-based, as on the slides).
EXPECTED_MERGES = {
    "single": [
        ({3, 6}, 0.11),
        ({2, 5}, 0.14),
        ({2, 3, 5, 6}, 0.15),
        ({2, 3, 4, 5, 6}, 0.15),
        ({1, 2, 3, 4, 5, 6}, 0.22),
    ],
    "complete": [
        ({3, 6}, 0.11),
        ({2, 5}, 0.14),
        ({3, 4, 6}, 0.22),
        ({1, 2, 5}, 0.34),
        ({1, 2, 3, 4, 5, 6}, 0.39),
    ],
    "average": [
        ({3, 6}, 0.11),
        ({2, 5}, 0.14),
        ({3, 4, 6}, 0.185),
        ({2, 3, 4, 5, 6}, 0.26),
        ({1, 2, 3, 4, 5, 6}, 0.28),
    ],
    # Ward nesting as drawn on slide 13 (distances come from Lance–Williams,
    # not printed on the slide).
    "ward": [
        ({3, 6}, None),
        ({2, 5}, None),
        ({3, 4, 6}, None),
        ({1, 3, 4, 6}, None),
        ({1, 2, 3, 4, 5, 6}, None),
    ],
}

# Slide 12 — a clean 2-D example of centroid *inversion* (the next merge
# height can be smaller than the previous one).  Three tight pairs: L, R, T.
# After L, R and T form, R is closer to T than to L; merging R with T then
# moves the centroid toward L, so d(L, R∪T) < d(R, T).
CENTROID_LABELS = np.array(["L1", "L2", "R1", "R2", "T1", "T2"])
CENTROID_POINTS = np.array([
    [0.0, 0.0],
    [0.2, 0.0],
    [8.0, 0.0],
    [8.2, 0.0],
    [4.3, 6.0],
    [4.5, 6.0],
], dtype=float)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def banner(title: str, slides: str) -> None:
    line = "=" * 74
    print(f"\n{line}")
    print(f"  {title}")
    print(f"  ({slides})")
    print(line)


def fmt(x: float, nd: int = 4) -> str:
    """Pretty-print a distance, keeping exact lecture values readable."""
    if abs(x - np.sqrt(5)) < 1e-12:
        return f"√5 ≈ {x:.{nd}f}"
    if abs(x - np.sqrt(8)) < 1e-12:
        return f"√8 ≈ {x:.{nd}f}"
    if abs(x - round(x)) < 1e-12:
        return f"{int(round(x))}"
    return f"{x:.{nd}f}"


def print_matrix(D: np.ndarray, labels, title: str = "Proximity matrix",
                 nd: int = 3) -> None:
    labels = list(labels)
    width = max(6, nd + 4, max(len(str(lb)) for lb in labels) + 1)
    header = " " * width + "".join(f"{str(lb):>{width}}" for lb in labels)
    print(f"  {title}:")
    print("  " + header)
    for i, lb in enumerate(labels):
        row = f"  {str(lb):>{width}}"
        for j in range(len(labels)):
            if j < i:
                row += f"{D[i, j]:>{width}.{nd}f}"
            elif j == i:
                row += f"{0:>{width}.{nd}f}"
            else:
                row += f"{'':>{width}}"
        print(row)


def pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    return squareform(pdist(X, metric="euclidean"))


def sse(X: np.ndarray) -> float:
    """SSE(C) = Σ_{x in C} ||x − μ_C||²   (slide 6, Ward’s method)."""
    if len(X) == 0:
        return 0.0
    mu = X.mean(axis=0)
    return float(np.sum((X - mu) ** 2))


def cluster_distance(idx_i, idx_j, method: str, D: np.ndarray,
                     points: np.ndarray | None = None) -> float:
    """d(C_i, C_j) exactly as defined on Lecture 3, slide 6."""
    idx_i = list(idx_i)
    idx_j = list(idx_j)
    if method == "single":      # MIN: closest pair, one point from each cluster
        return float(min(D[a, b] for a in idx_i for b in idx_j))
    if method == "complete":    # MAX: farthest pair, one point from each cluster
        return float(max(D[a, b] for a in idx_i for b in idx_j))
    if method == "average":     # group average / UPGMA
        vals = [D[a, b] for a in idx_i for b in idx_j]
        return float(sum(vals) / len(vals))
    if method == "centroid":    # ||μ_i − μ_j||
        if points is None:
            raise ValueError("centroid linkage needs point coordinates")
        mu_i = points[idx_i].mean(axis=0)
        mu_j = points[idx_j].mean(axis=0)
        return float(np.linalg.norm(mu_i - mu_j))
    if method == "ward":        # SSE(C_i ∪ C_j) − SSE(C_i) − SSE(C_j)
        if points is None:
            raise ValueError("Ward’s method needs point coordinates")
        xi, xj = points[idx_i], points[idx_j]
        return sse(np.vstack([xi, xj])) - sse(xi) - sse(xj)
    raise ValueError(f"unknown method: {method}")


def lance_williams_ward(D: np.ndarray, idx_i, idx_j, idx_k) -> float:
    """
    Lance–Williams update for Ward, used when we only have a proximity
    matrix (the six-point example).  Returns the same distance scipy uses,
    which is sqrt(2 · ΔSSE) when the distances are Euclidean.
    """
    ni, nj, nk = len(idx_i), len(idx_j), len(idx_k)
    # Need d(Ci,Ck), d(Cj,Ck), d(Ci,Cj) in the *current* Ward metric.
    # For the first steps these equal the original pairwise distances.
    # We therefore only call this through naive_agglomerative_ward_from_D,
    # which stores the running cluster-to-cluster Ward distances.
    raise RuntimeError("use naive_agglomerative with running distances")


def naive_agglomerative(
    D: np.ndarray,
    method: str,
    labels=None,
    points: np.ndarray | None = None,
    verbose: bool = True,
    print_candidates: bool = False,
) -> np.ndarray:
    """
    The basic algorithm from slide 5:

        Compute the similarity matrix
        Repeat
            Merge the closest two clusters
            Update the similarity matrix
        Until only one cluster remains

    The merge loop never changes.  Only d(C_i, C_j) does (slide 6).

    Returns a scipy-compatible linkage matrix Z of shape (n-1, 4):
        [cluster_id_a, cluster_id_b, distance, size]
    Cluster ids 0..n-1 are original points; n, n+1, … are merged clusters
    in the order they were formed.

    For method='ward' the distance column is ΔSSE (slide 6), which is *not*
    the same number scipy.linkage(..., method='ward') stores.  See
    ward_delta_sse_to_scipy().
    """
    n = D.shape[0]
    if labels is None:
        labels = [str(i + 1) for i in range(n)]
    else:
        labels = [str(lb) for lb in labels]

    # Active clusters: id -> set of original point indices
    clusters: dict[int, set[int]] = {i: {i} for i in range(n)}
    active = list(range(n))
    Z = np.zeros((n - 1, 4), dtype=float)

    if verbose:
        print(f"\n  Naive agglomerative clustering  (linkage = {method})")
        print_matrix(D, labels, title="Initial proximity matrix (pairwise distances)")

    for step in range(n - 1):
        # Search for the closest pair among the remaining clusters — O(m²)
        # at iteration i, where m = n − i, as on slide 14.
        best = None  # (dist, i_pos, j_pos)
        if print_candidates and verbose:
            print(f"\n  Step {step + 1}: distances between remaining clusters")
        for a in range(len(active)):
            for b in range(a + 1, len(active)):
                d = cluster_distance(clusters[active[a]], clusters[active[b]],
                                     method, D, points)
                if print_candidates and verbose:
                    la = cluster_name(clusters[active[a]], labels)
                    lb = cluster_name(clusters[active[b]], labels)
                    print(f"    d({la}, {lb}) = {fmt(d, 4)}")
                # Tie-break (when d is equal): prefer the pair whose union is
                # larger, then lower positions in the active list.  On the
                # lecture's 6-point single-link example this picks
                # {3,6}+{2,5} over {3,6}+{4} at d=0.15, matching the slide
                # (and scipy).
                union = len(clusters[active[a]]) + len(clusters[active[b]])
                key = (round(d, 12), -union, a, b)
                if best is None or key < best:
                    best = key

        dist, _, a, b = best
        dist = cluster_distance(clusters[active[a]], clusters[active[b]],
                                method, D, points)
        id_a, id_b = active[a], active[b]
        if id_a > id_b:
            id_a, id_b = id_b, id_a
        members_a = clusters[id_a]
        members_b = clusters[id_b]
        new_id = n + step
        clusters[new_id] = members_a | members_b
        Z[step] = [id_a, id_b, dist, len(clusters[new_id])]

        if verbose:
            print(f"\n  Merge {step + 1}: "
                  f"{cluster_name(members_a, labels)}  +  "
                  f"{cluster_name(members_b, labels)}    "
                  f"at d = {fmt(dist, 4)}")
            print(f"           new cluster: {cluster_name(clusters[new_id], labels)}"
                  f"   (size {len(clusters[new_id])})")

        # Drop the two merged clusters, add the new one.
        keep = [cid for cid in active if cid not in (id_a, id_b)]
        active = keep + [new_id]

        if verbose and len(active) > 1:
            # Updated proximity matrix between remaining clusters
            m = len(active)
            D_cur = np.zeros((m, m))
            cur_labels = [cluster_name(clusters[cid], labels) for cid in active]
            for i in range(m):
                for j in range(i + 1, m):
                    D_cur[i, j] = D_cur[j, i] = cluster_distance(
                        clusters[active[i]], clusters[active[j]],
                        method, D, points)
            print_matrix(D_cur, cur_labels, title="Updated proximity matrix")

    return Z


def cluster_name(members, labels) -> str:
    ids = sorted(members)
    if len(ids) == 1:
        return str(labels[ids[0]])
    return "{" + ",".join(str(labels[i]) for i in ids) + "}"


def ward_delta_sse_to_scipy(delta_sse: float) -> float:
    """scipy.linkage(..., 'ward') stores sqrt(2 · ΔSSE), not ΔSSE itself."""
    return float(np.sqrt(2.0 * delta_sse))


def scipy_ward_to_delta_sse(scipy_dist: float) -> float:
    return float((scipy_dist ** 2) / 2.0)


def linkage_from_points_or_D(method: str, points=None, D=None) -> np.ndarray:
    """scipy.linkage for the five lecture methods."""
    if method in ("centroid", "ward"):
        if points is None:
            raise ValueError(f"{method} needs coordinates for scipy")
        return linkage(points, method=method)
    if D is None:
        D = pairwise_euclidean(points)
    return linkage(squareform(D, checks=False), method=method)


def partitions_after_each_merge(Z: np.ndarray, n: int) -> list[list[set[int]]]:
    """After merge k, the partition of {0..n-1} into n-k clusters."""
    clusters = {i: {i} for i in range(n)}
    active = set(range(n))
    history = []
    for step in range(Z.shape[0]):
        a, b = int(Z[step, 0]), int(Z[step, 1])
        new_id = n + step
        clusters[new_id] = clusters[a] | clusters[b]
        active.discard(a)
        active.discard(b)
        active.add(new_id)
        history.append([set(clusters[cid]) for cid in sorted(active)])
    return history


def new_cluster_members(Z: np.ndarray, n: int) -> list[set[int]]:
    """The set of original points in the cluster created at each merge."""
    clusters = {i: {i} for i in range(n)}
    out = []
    for step in range(Z.shape[0]):
        a, b = int(Z[step, 0]), int(Z[step, 1])
        clusters[n + step] = clusters[a] | clusters[b]
        out.append(set(clusters[n + step]))
    return out


def compare_trees(Z_a, Z_b, n: int, name_a: str, name_b: str,
                  distance_xform=None, atol: float = 1e-8) -> bool:
    """
    Check that two linkage trees produce the same new-cluster sets
    (tie-breaking may swap the order of equally-distant merges, so we
    compare the partition after each unique distance, plus the bag of
    merged sets).  Distances are compared when both trees share a merge.
    """
    sets_a = new_cluster_members(Z_a, n)
    sets_b = new_cluster_members(Z_b, n)
    dists_a = Z_a[:, 2].copy()
    dists_b = Z_b[:, 2].copy()
    if distance_xform is not None:
        dists_a = np.array([distance_xform(d) for d in dists_a])

    ok = True
    # Same bag of merged sets (order can differ only on exact ties).
    frozens_a = [frozenset(s) for s in sets_a]
    frozens_b = [frozenset(s) for s in sets_b]
    if frozens_a == frozens_b:
        print(f"  ✓ {name_a} and {name_b}: merge sets match (same order).")
        for k, (da, db) in enumerate(zip(dists_a, dists_b), start=1):
            if not np.isclose(da, db, atol=atol, rtol=1e-8):
                print(f"    ✗ distance mismatch at merge {k}: "
                      f"{da:.6f} vs {db:.6f}")
                ok = False
        if ok:
            print(f"  ✓ {name_a} and {name_b}: merge distances match.")
        return ok

    if sorted(frozens_a, key=lambda s: (len(s), tuple(sorted(s)))) == \
       sorted(frozens_b, key=lambda s: (len(s), tuple(sorted(s)))):
        print(f"  ~ {name_a} and {name_b}: same merge sets, different order "
              f"(usually a tie).")
        return True

    # Compare final partitions at each k (number of clusters).
    parts_a = partitions_after_each_merge(Z_a, n)
    parts_b = partitions_after_each_merge(Z_b, n)
    all_parts_ok = True
    for k in range(n - 1):
        fa = sorted([frozenset(s) for s in parts_a[k]], key=lambda s: min(s))
        fb = sorted([frozenset(s) for s in parts_b[k]], key=lambda s: min(s))
        if fa != fb:
            all_parts_ok = False
            break
    if all_parts_ok:
        print(f"  ~ {name_a} and {name_b}: partitions at every K match, "
              f"but the recorded merge-set order differs.")
        return True

    print(f"  ✗ {name_a} and {name_b}: trees differ.")
    print(f"     {name_a} merges: {[{labels_from_set(s)} for s in sets_a]}")
    print(f"     {name_b} merges: {[{labels_from_set(s)} for s in sets_b]}")
    return False


def labels_from_set(s: set[int]) -> str:
    return "{" + ",".join(str(i + 1) for i in sorted(s)) + "}"


def sklearn_linkage_matrix(X=None, D=None, method: str = "single") -> np.ndarray:
    """
    Fit sklearn.cluster.AgglomerativeClustering and rebuild a scipy-style
    linkage matrix from children_ and distances_.
    """
    kwargs = dict(n_clusters=None, distance_threshold=0.0, linkage=method,
                  compute_distances=True)
    if method == "ward":
        if X is None:
            raise ValueError("sklearn Ward needs coordinates")
        model = AgglomerativeClustering(**kwargs)
        model.fit(X)
    elif D is not None:
        model = AgglomerativeClustering(metric="precomputed", **kwargs)
        model.fit(D)
    else:
        model = AgglomerativeClustering(metric="euclidean", **kwargs)
        model.fit(X)

    n = model.n_leaves_
    children = model.children_
    dists = model.distances_
    # sizes
    sizes = np.zeros(n - 1)
    for i, (a, b) in enumerate(children):
        sa = 1 if a < n else sizes[a - n]
        sb = 1 if b < n else sizes[b - n]
        sizes[i] = sa + sb
    Z = np.column_stack([children.astype(float), dists, sizes])
    return Z


def check_expected_six(method: str, Z: np.ndarray) -> bool:
    """Confirm the six-point worked example matches the lecture arithmetic."""
    expected = EXPECTED_MERGES[method]
    got = new_cluster_members(Z, 6)
    ok = True
    print(f"\n  Checking against the lecture's {method} worked example:")
    for k, ((exp_set, exp_d), got_set) in enumerate(zip(expected, got), start=1):
        # expected sets are 1-based labels
        got_labels = {i + 1 for i in got_set}
        same = got_labels == exp_set
        d = Z[k - 1, 2]
        d_ok = exp_d is None or abs(d - exp_d) < 1e-9
        mark = "✓" if (same and d_ok) else "✗"
        d_str = fmt(d, 4) if exp_d is None else (
            f"{fmt(d, 4)}  (slide: {exp_d})")
        print(f"    {mark} merge {k}: {cluster_name(got_set, SIX_LABELS)}"
              f"   d = {d_str}")
        if not same or not d_ok:
            ok = False
            if not same:
                print(f"      expected {exp_set}")
    return ok


def save_fig(fig: plt.Figure, outdir: Path, name: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  saved {path}")
    return path


def maybe_show(show: bool) -> None:
    if show:
        plt.show()
    else:
        plt.close("all")


def draw_convex_outline(ax, pts, padding=0.35, edgecolor=SLIDE_ORANGE, lw=1.8,
                        linestyle="-", alpha=0.95):
    """Fitted ellipse around a cluster — closer to the lecture's nested ovals
    than a raw convex hull."""
    pts = np.asarray(pts, dtype=float)
    mu = pts.mean(axis=0)
    scale = 1.45
    min_r = max(float(padding), 1e-6)
    if len(pts) == 1:
        width = height = 2.4 * min_r
        angle = 0.0
    else:
        Xc = pts - mu
        if len(pts) == 2 or np.linalg.matrix_rank(Xc, tol=1e-12) < 2:
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            ev0 = Vt[0]
            ev1 = np.array([-ev0[1], ev0[0]])
            evecs = np.column_stack([ev0, ev1])
        else:
            cov = np.atleast_2d(np.cov(pts.T))
            if cov.shape == (1, 1):
                cov = np.diag([float(cov), float(cov)])
            _, evecs = np.linalg.eigh(cov)
        # Half-axes from the max projection on each principal direction,
        # then grow by the smallest factor that actually contains every
        # point (a point in a diagonal direction can sit outside the
        # axis-aligned-in-PCA ellipse).
        half = []
        evs = []
        for i in range(2):
            ev = evecs[:, i]
            ev = ev / (np.linalg.norm(ev) + 1e-15)
            evs.append(ev)
            half.append(max(float(np.max(np.abs(Xc @ ev))), 1e-15))
        evs = np.vstack(evs)
        projs = Xc @ evs.T  # (n, 2)
        radius = np.sqrt((projs[:, 0] / half[0]) ** 2 + (projs[:, 1] / half[1]) ** 2)
        k = max(float(np.max(radius)), 1.0) * scale
        widths = [max(half[0] * k, min_r), max(half[1] * k, min_r)]
        angle = np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0]))
        width, height = 2.0 * widths[0], 2.0 * widths[1]
    ell = Ellipse(mu, width, height, angle=angle, fill=False,
                  edgecolor=edgecolor, lw=lw, linestyle=linestyle,
                  alpha=alpha, zorder=2)
    ax.add_patch(ell)
    return mu, width, height, angle


def reorder_linkage(Z, preferred_leaf_order):
    """Swap children so the dendrogram leaf order follows the lecture figures."""
    Z = np.asarray(Z, dtype=float).copy()
    n = len(preferred_leaf_order)
    rank = {int(leaf): i for i, leaf in enumerate(preferred_leaf_order)}

    def min_rank(node):
        node = int(node)
        if node < n:
            return rank.get(node, node)
        a, b = int(Z[node - n, 0]), int(Z[node - n, 1])
        return min(min_rank(a), min_rank(b))

    for i in range(len(Z)):
        a, b = int(Z[i, 0]), int(Z[i, 1])
        if min_rank(a) > min_rank(b):
            Z[i, 0], Z[i, 1] = b, a
    return Z



def plot_points(ax, X, labels, colors=None, title="", xlabel=None, ylabel=None):
    ax.scatter(X[:, 0], X[:, 1], s=70, c=colors if colors is not None else "#1f77b4",
               zorder=5, edgecolors="k", linewidths=0.6)
    if labels is not None:
        for (x, y), lb in zip(X, labels):
            ax.annotate(str(lb), (x, y), textcoords="offset points",
                        xytext=(6, 6), fontsize=10, fontweight="bold", zorder=6)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)


def leaf_order_from_Z(Z, n) -> list[int]:
    """Left-to-right leaf order scipy.dendrogram would use by default."""
    def rec(id_):
        if id_ < n:
            return [id_]
        a, b = int(Z[id_ - n, 0]), int(Z[id_ - n, 1])
        return rec(a) + rec(b)
    return rec(n + Z.shape[0] - 1)


def plot_dendro(ax, Z, labels, title="", color_threshold=None, xlabel=None,
                leaf_order=None):
    if leaf_order is not None:
        Z = reorder_linkage(Z, leaf_order)
    dendrogram(Z, labels=list(labels), ax=ax,
               color_threshold=0 if color_threshold is None else color_threshold,
               above_threshold_color="#1f77b4")
    ax.set_title(title)
    ax.set_ylabel("distance between the merged clusters")
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.yaxis.grid(True, alpha=0.3)


def embed_six_points(D: np.ndarray) -> np.ndarray:
    """
    Classical MDS of the six-point proximity matrix, oriented so the
    layout matches the lecture figures (point 5 on the left, point 1 on top).
    The 2-D reconstruction error is tiny (~0.006); clustering itself always
    uses the original matrix, not these coordinates, except for Ward / centroid
    visualizations that need a picture.
    """
    n = D.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ (D ** 2) @ H
    evals, evecs = np.linalg.eigh(B)
    idx = np.argsort(evals)[::-1]
    evals, evecs = evals[idx], evecs[:, idx]
    X = evecs[:, :2] * np.sqrt(np.maximum(evals[:2], 0.0))
    # Canonical orientation (eigenvectors have arbitrary sign).
    if X[4, 0] > 0:    # point 5 should sit on the left
        X[:, 0] *= -1
    if X[0, 1] < 0:    # point 1 should sit on top
        X[:, 1] *= -1
    return X


def outlines_from_Z(ax, X, Z, n, labels, max_steps=None, color=SLIDE_ORANGE,
                    annotate=True):
    """Draw nested elliptical outlines in merge order, with red step numbers
    like the lecture figures."""
    clusters = {i: {i} for i in range(n)}
    last = Z.shape[0] if max_steps is None else min(max_steps, Z.shape[0])
    records = []
    for step in range(last):
        a, b = int(Z[step, 0]), int(Z[step, 1])
        members = clusters[a] | clusters[b]
        clusters[n + step] = members
        records.append((step, members))
    span = float(np.ptp(X))
    # Draw large (late) outlines first so early tight ones sit on top.
    for step, members in records[::-1]:
        pts = X[sorted(members)]
        pad = 0.045 * span * (0.8 + 0.12 * len(members))
        mu, width, height, angle = draw_convex_outline(
            ax, pts, padding=pad, edgecolor=color, lw=1.5)
        if annotate:
            theta = np.radians(angle)
            rot = np.array([[np.cos(theta), -np.sin(theta)],
                            [np.sin(theta),  np.cos(theta)]])
            candidates = [
                mu + rot @ np.array([ width / 2, 0.0]),
                mu + rot @ np.array([-width / 2, 0.0]),
                mu + rot @ np.array([0.0,  height / 2]),
                mu + rot @ np.array([0.0, -height / 2]),
            ]
            top = max(candidates, key=lambda p: p[1])
            ax.text(top[0], top[1] + 0.03 * span, str(step + 1),
                    color="red", fontsize=11, fontweight="bold",
                    ha="center", va="bottom", zorder=7,
                    clip_on=False)
    ax.margins(0.16)
    ax.autoscale_view()



# ---------------------------------------------------------------------------
# Silhouette coefficient (Tan, Steinbach & Kumar) — not on the Lecture 3
# slides; it is the textbook cluster-validity measure used to judge a cut.
# ---------------------------------------------------------------------------
def silhouette_samples_textbook(X, labels, metric="euclidean"):
    """Per-point sᵢ, or None if undefined (K = 1 or K = n).

    aᵢ = mean distance from i to the other points in its own cluster
    bᵢ = min over other clusters C of (mean distance from i to points in C)
    sᵢ = (bᵢ − aᵢ) / max(aᵢ, bᵢ)
    A singleton has sᵢ = 0, as in sklearn.
    """
    X = np.asarray(X, float)
    labels = np.asarray(labels)
    n = len(labels)
    k = len(np.unique(labels))
    if n < 3 or not (2 <= k <= n - 1):
        return None
    D = squareform(pdist(X, metric=metric))
    members = {c: np.flatnonzero(labels == c) for c in np.unique(labels)}
    s = np.zeros(n)
    for i in range(n):
        own = members[labels[i]]
        if len(own) == 1:
            s[i] = 0.0
            continue
        a = float(D[i, own[own != i]].mean())
        b = min(float(D[i, members[c]].mean())
                for c in members if c != labels[i])
        denom = max(a, b)
        s[i] = 0.0 if denom == 0.0 else (b - a) / denom
    return s


def silhouette_score_textbook(X, labels, metric="euclidean"):
    s = silhouette_samples_textbook(X, labels, metric)
    return None if s is None else float(np.mean(s))


def plot_silhouette_bars(ax, samples, labels, palette, title=""):
    """Classic sideways silhouette bars, grouped by cluster."""
    samples = np.asarray(samples, float)
    labels = np.asarray(labels)
    y = 0
    ticks, ticklabels = [], []
    gap = 1.6
    for j, c in enumerate(np.unique(labels)):
        idx = np.flatnonzero(labels == c)
        idx = idx[np.argsort(-samples[idx], kind="stable")]
        color = palette[j % len(palette)]
        ax.barh(np.arange(y, y + len(idx)), samples[idx],
                height=0.9, color=color, edgecolor="none", zorder=3)
        mid = y + (len(idx) - 1) / 2
        ticks.append(mid)
        ticklabels.append(f"cluster {j + 1}\n$\\bar s$ = {samples[idx].mean():+.2f}")
        y += len(idx) + gap
    mean_s = float(np.mean(samples))
    ax.axvline(mean_s, color="k", ls="--", lw=1.5, zorder=4,
               label=f"mean $s$ = {mean_s:+.3f}")
    ax.set_xlim(min(-0.15, float(samples.min()) - 0.05), 1.05)
    ax.set_ylim(-0.8, y - gap + 0.8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(ticklabels, fontsize=9)
    ax.set_xlabel(r"$s_i$  (closer to +1 is a better fit)")
    ax.axvline(0, color="#888", lw=0.8, zorder=2)
    ax.grid(True, axis="x", alpha=0.3)
    if title:
        ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)


# Figure-output path: next to this script, unless --outdir is given.
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTDIR = SCRIPT_DIR / "lec3_figures"
OUTDIR = DEFAULT_OUTDIR
SHOW = False
ALL_SAVED: list[Path] = []


# ===========================================================================
# Sections, in lecture order
# ===========================================================================

def section_01_agglomerative_vs_divisive():
    banner("Hierarchical clustering: agglomerative vs. divisive", "slide 2")
    print("""
  K-Means (previous lecture) is a *partitional* algorithm: its output is
  K disjoint groups.

  Hierarchical clustering instead builds a *hierarchy* of clusters.  The
  two main approaches are:

    Agglomerative (bottom-up) — start with each point as its own cluster
        and, at each step, merge the closest pair of clusters.  Eventually
        only one cluster remains.  This is the method used throughout the
        lecture (and in the rest of this script).

    Divisive (top-down) — start with one cluster containing all points
        and, at each step, split one cluster into two.  Eventually each
        point is in a singleton cluster.

  The lecture notes that agglomerative clustering is much more common
  than divisive clustering, and it does not present a specific divisive
  algorithm (no DIANA, no MST-based split).  The short illustration
  below is therefore only to make the contrast concrete: we recursively
  split a cluster with 2-means, which is *not* a method taught on the
  slides.
""")

    # Conceptual divisive illustration on the 7-point grid example.
    X, labels = GRID_POINTS, GRID_LABELS
    print("  Conceptual illustration (NOT a lecture algorithm)")
    print("  Starting from one cluster {A,B,C,D,E,F,G} and splitting with 2-means:\n")

    def recursive_split(indices, depth, tag):
        names = "{" + ",".join(labels[i] for i in sorted(indices)) + "}"
        indent = "    " * depth
        if len(indices) <= 1:
            print(f"  {indent}{tag} {names}  (singleton — stop)")
            return
        print(f"  {indent}{tag} {names}")
        if len(indices) == 2:
            i, j = indices
            print(f"  {indent}    split into {{{labels[i]}}} and {{{labels[j]}}}")
            return
        km = KMeans(n_clusters=2, random_state=SEED, n_init=10)
        pred = km.fit_predict(X[indices])
        left = [indices[k] for k in range(len(indices)) if pred[k] == 0]
        right = [indices[k] for k in range(len(indices)) if pred[k] == 1]
        recursive_split(left, depth + 1, "L")
        recursive_split(right, depth + 1, "R")

    recursive_split(list(range(len(X))), 0, "*")
    print("\n  The rest of the demo follows the agglomerative path taught in class.")
    return True


def section_02_grid_example(outdir: Path, show: bool):
    banner("2-D grid example and the dendrogram", "slide 3")
    X, labels = GRID_POINTS, GRID_LABELS
    D = pairwise_euclidean(X)
    print("""
  The lecture's running 2-D example (grid coordinates, points A–G):
""")
    for lb, (x, y) in zip(labels, X):
        print(f"    {lb}: ({int(x)}, {int(y)})")
    print_matrix(D, labels, title="Euclidean proximity matrix", nd=3)

    print("""
  A *dendrogram* is a tree of the merges.  The height of a horizontal bar
  is the distance between the two clusters it merges (slide 3).

  The dendrogram on the slide is single-link (MIN) clustering:
    A+B at 1,   D+E at 2,   {D,E}+C at 3,
    F+G at 4,   {F,G}+{C,D,E} at 5,   {A,B}+the rest at 6.
""")

    Z = naive_agglomerative(D, "single", labels=labels, points=X, verbose=True)
    Z_scipy = linkage(X, method="single")
    ok = compare_trees(Z, Z_scipy, 7, "from-scratch single", "scipy single")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    ax = axes[0]
    ax.set_xlim(-4.0, 12.0)
    ax.set_ylim(-4.0, 17.0)
    ax.set_xticks(range(0, 9, 2))
    ax.set_yticks(range(0, 13, 2))
    # Nested outlines in the same grouping as the slide
    # (draw late/large first).
    outlines_from_Z(ax, X, Z, 7, labels, color=SLIDE_ORANGE, annotate=False)
    plot_points(ax, X, labels, colors="#4C78A8",
                title="2-D example (grid coordinates)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax = axes[1]
    plot_dendro(ax, Z, labels,
                title="Dendrogram — a tree of the merges",
                leaf_order=[0, 1, 5, 6, 3, 4, 2])  # A B F G D E C, as on the slide
    ax.set_ylabel("distance between the merged clusters")
    fig.suptitle("Lecture 3, slide 3 — single-link hierarchy of A–G",
                 fontsize=13, y=1.02)
    ALL_SAVED.append(save_fig(fig, outdir, "fig01_grid_example.png"))
    maybe_show(show)
    return ok


def section_03_objective():
    banner("Objective function: local vs. global", "slide 4")
    print("""
  K-means, in Euclidean space, minimises a *global* objective: SSE of the
  final partition.  The final clustering has to satisfy that criterion.

  Hierarchical algorithms use a *local* objective: a criterion for which
  two clusters to merge now, not a score of the final tree.  For example,
  single link merges the two clusters whose closest points (one from each
  cluster) are nearest to each other.

  Consequence (taken up again in the summary, slide 15): no global
  objective is optimised, and a merge, once made, is final.

  A small check on the A–G data: the 2-cluster single-link cut is
  {A,B} vs. everyone else, because the last merge (height 6) is A,B with
  the rest.  That is *not* the SSE-optimal 2-partition — K-means (and
  Ward, which is the greedy hierarchical analogue of K-means) prefer a
  more balanced geometric split.
""")
    X, labels = GRID_POINTS, GRID_LABELS
    Z_single = linkage(X, method="single")
    Z_ward = linkage(X, method="ward")
    cut_s = fcluster(Z_single, t=2, criterion="maxclust")
    cut_w = fcluster(Z_ward, t=2, criterion="maxclust")
    km = KMeans(n_clusters=2, random_state=SEED, n_init=10).fit(X)

    def named(pred):
        groups = defaultdict(list)
        for lb, c in zip(labels, pred):
            groups[c].append(lb)
        return ["".join(v) for v in groups.values()]

    def sse_of(pred):
        total = 0.0
        for c in np.unique(pred):
            total += sse(X[pred == c])
        return total

    print(f"  Single-link 2-cluster cut: {named(cut_s)}   SSE = {sse_of(cut_s):.3f}")
    print(f"  Ward         2-cluster cut: {named(cut_w)}   SSE = {sse_of(cut_w):.3f}")
    print(f"  K-means      2-cluster cut: {named(km.labels_)}   SSE = {km.inertia_:.3f}")
    print("  Ward and K-means agree here; single link does not — local ≠ global.")
    return True


def section_04_basic_algorithm(outdir: Path, show: bool):
    banner("The basic algorithm and the 3-point proximity matrix", "slide 5")
    X, labels = THREE_POINTS, THREE_LABELS
    D = pairwise_euclidean(X)
    print("""
  Slide 5 works the algorithm on three points, (0,0), (1,0), (2,2),
  with Euclidean distances, and shows the single-link update:

      C1 = {(0,0), (1,0)},   C2 = {(2,2)}
      d(C1, C2) = min{√8, √5} = √5
""")
    print(f"  √8 = {np.sqrt(8):.6f},   √5 = {np.sqrt(5):.6f}")
    Z = naive_agglomerative(D, "single", labels=labels, points=X,
                            verbose=True, print_candidates=True)

    # Explicit confirmation of the slide identity.
    d_min = min(D[2, 0], D[2, 1])
    print(f"\n  Check: min{{√8, √5}} = {fmt(d_min, 6)}   "
          f"(matches the last merge: {fmt(Z[1, 2], 6)})")
    ok = np.isclose(d_min, np.sqrt(5)) and np.isclose(Z[0, 2], 1.0)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    # first cluster oval around (0,0) and (1,0)
    draw_convex_outline(ax, X[:2], padding=0.28, edgecolor=SLIDE_ORANGE, lw=2)
    plot_points(ax, X, ["(0,0)", "(1,0)", "(2,2)"], colors="#E6550D")
    ax.annotate("", xy=X[2], xytext=X[1],
                arrowprops=dict(arrowstyle="<->", color="#4C78A8", lw=1.4))
    ax.annotate("", xy=X[2], xytext=X[0],
                arrowprops=dict(arrowstyle="<->", color="#9E9E9E", lw=1.0,
                                linestyle="--"))
    mid_b = 0.5 * (X[1] + X[2])
    mid_a = 0.5 * (X[0] + X[2]) + np.array([-0.15, 0.1])
    ax.text(mid_b[0] + 0.12, mid_b[1], "√5", color="#4C78A8", fontsize=12)
    ax.text(mid_a[0] - 0.35, mid_a[1] + 0.15, "√8", color="#9E9E9E", fontsize=12)
    ax.set_title("Slide 5 — single link: d(C1, C2) = min{√8, √5} = √5")
    ax.set_xlim(-0.8, 2.8)
    ax.set_ylim(-0.8, 2.8)
    ALL_SAVED.append(save_fig(fig, outdir, "fig02_three_points_basic_algorithm.png"))
    maybe_show(show)
    return ok


def section_05_distance_measures():
    banner("Similarity / distance measures between clusters", "slide 6")
    print("""
  The merge loop never changes.  Only the definition of d(C_i, C_j) does.

    Method                     d(C_i, C_j)
    ----------------------     ---------------------------------------------
    MIN (single link)          min_{x in Ci, y in Cj} ||x − y||
    MAX (complete link)        max_{x in Ci, y in Cj} ||x − y||
    Group average (UPGMA)      1/(|Ci|·|Cj|) · Σ_x Σ_y ||x − y||
    Distance between           ||μ_i − μ_j||
      centroids
    Ward’s method              SSE(Ci ∪ Cj) − SSE(Ci) − SSE(Cj)
                               SSE(C) = Σ_{x in C} ||x − μ_C||²

  After the first merge of the 3-point example,
  C1 = {(0,0),(1,0)},  C2 = {(2,2)},  these five numbers are:
""")
    X = THREE_POINTS
    D = pairwise_euclidean(X)
    c1, c2 = {0, 1}, {2}
    for method in ("single", "complete", "average", "centroid", "ward"):
        d = cluster_distance(c1, c2, method, D, X)
        note = {
            "single": "min{√8, √5} = √5",
            "complete": "max{√8, √5} = √8",
            "average": "(√8 + √5)/2",
            "centroid": "||(0.5, 0) − (2, 2)|| = 2.5",
            "ward": "ΔSSE = (2·1)/3 · ||μ1−μ2||² = 25/6 ≈ 4.1667",
        }[method]
        print(f"    {method:10s}  d = {d:.6f}    {note}")

    # Exact checks
    mu1 = X[[0, 1]].mean(axis=0)
    mu2 = X[2]
    d_cent = np.linalg.norm(mu1 - mu2)
    d_ward = sse(X) - sse(X[[0, 1]]) - sse(X[[2]])
    ok = (
        np.isclose(cluster_distance(c1, c2, "single", D, X), np.sqrt(5))
        and np.isclose(cluster_distance(c1, c2, "complete", D, X), np.sqrt(8))
        and np.isclose(cluster_distance(c1, c2, "average", D, X),
                       0.5 * (np.sqrt(8) + np.sqrt(5)))
        and np.isclose(d_cent, 2.5)
        and np.isclose(d_ward, 25.0 / 6.0)
    )
    print(f"\n  Exact centroid distance is {d_cent:.6f} (expected 2.5).")
    print(f"  Exact Ward ΔSSE is {d_ward:.6f} (expected 25/6 = {25/6:.6f}).")
    print("  ✓ all five slide-6 formulas checked on the 3-point data."
          if ok else "  ✗ a formula did not match.")
    return ok


def section_06_single_link_worked(outdir: Path, show: bool):
    banner("MIN — single link, worked example", "slides 7–8")
    print("""
  Single link: the distance between two clusters is the distance of the
  two *closest* points from different clusters.

  Property (slide 7): sensitive to noise between clusters (*chaining*) —
  a few points in the gap can cause two clusters to merge.
""")
    D, labels = SIX_D, SIX_LABELS
    Z = naive_agglomerative(D, "single", labels=labels, verbose=True,
                            print_candidates=True)
    ok_slide = check_expected_six("single", Z)
    Z_scipy = linkage(squareform(D), method="single")
    Z_sk = sklearn_linkage_matrix(D=D, method="single")
    ok_sp = compare_trees(Z, Z_scipy, 6, "from-scratch single", "scipy single")
    ok_sk = compare_trees(Z, Z_sk, 6, "from-scratch single", "sklearn single")

    X_emb = embed_six_points(D)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    ax = axes[0]
    outlines_from_Z(ax, X_emb, Z, 6, labels, color="#444444", annotate=True)
    plot_points(ax, X_emb, labels, colors="k",
                title="Nested clusters (single link)")
    ax = axes[1]
    plot_dendro(ax, Z, labels, title="Single-link dendrogram",
                leaf_order=[2, 5, 1, 4, 3, 0])  # 3 6 2 5 4 1
    # heights from the slide: 0.11, 0.14, 0.15, 0.15, 0.22
    fig.suptitle("Lecture 3, slide 7 — MIN (single link) on the 6-point example",
                 fontsize=13, y=1.02)
    ALL_SAVED.append(save_fig(fig, outdir, "fig03_six_points_single_link.png"))
    maybe_show(show)
    return ok_slide and ok_sp and ok_sk


def make_two_blobs_clear(rng):
    """Slide 8, top row: two well-separated blobs, single link should work."""
    left, _ = make_blobs(n_samples=50, centers=[[-3.2, 0.2]],
                         cluster_std=[[0.35, 0.45]], random_state=SEED)
    # slightly irregular left blob (stretch + a mild bend)
    left[:, 0] *= 1.15
    right, _ = make_blobs(n_samples=140, centers=[[2.3, 0.0]],
                          cluster_std=[[0.85, 0.70]], random_state=SEED + 1)
    X = np.vstack([left, right])
    y = np.array([0] * len(left) + [1] * len(right))
    return X, y


def make_bridge(rng):
    """Two blobs joined by a thin bridge, with a slightly weaker neck inside
    the right-hand mass.  Single link chains through the gap and then cuts
    the right-hand cluster (slide 8, bottom).  Complete link still separates
    the two blobs (slide 10, top)."""
    def _disk(center, n, radius):
        theta = rng.uniform(0, 2 * np.pi, n)
        r = radius * np.sqrt(rng.uniform(0, 1, n))
        return np.column_stack([center[0] + r * np.cos(theta),
                                center[1] + r * np.sin(theta)])

    def _ellipse(center, n, rx, ry):
        theta = rng.uniform(0, 2 * np.pi, n)
        r = np.sqrt(rng.uniform(0, 1, n))
        return np.column_stack([center[0] + rx * r * np.cos(theta),
                                center[1] + ry * r * np.sin(theta)])

    left = _disk((-2.5, 0.0), 80, 0.7)
    right = _ellipse((2.05, 0.0), 260, 2.05, 0.85)
    # leave a modest gap in the right-hand mass so its MST edge is weaker
    # than the bridge — the visual still reads as one elongated cluster
    neck = (right[:, 0] > 2.15) & (right[:, 0] < 2.50)
    right = right[~neck]
    xs = np.linspace(-1.75, 0.15, 16)
    bridge = np.column_stack([xs, rng.normal(0, 0.05, size=xs.shape)])
    X = np.vstack([left, right, bridge])
    y = np.array([0] * len(left) + [1] * len(right) + [2] * len(bridge))
    return X, y


def make_two_blobs_with_bridge(rng):
    """Two compact blobs with a thin noisy bridge and no weak neck inside
    either blob.  Complete link should still recover the two blobs
    (slide 10, top)."""
    def _disk(center, n, radius):
        theta = rng.uniform(0, 2 * np.pi, n)
        r = radius * np.sqrt(rng.uniform(0, 1, n))
        return np.column_stack([center[0] + r * np.cos(theta),
                                center[1] + r * np.sin(theta)])

    left = _disk((-2.2, 0.0), 80, 0.70)
    right = _disk((2.3, 0.0), 140, 1.00)
    xs = np.linspace(-1.4, 1.2, 16)
    bridge = np.column_stack([xs, rng.normal(0, 0.06, size=xs.shape)])
    X = np.vstack([left, right, bridge])
    y = np.array([0] * len(left) + [1] * len(right) + [2] * len(bridge))
    return X, y


def make_small_and_large_disk(rng):
    """Slide 10, bottom: a tiny cluster sitting just outside a large disk.
    Complete link is biased toward spherical clusters of similar diameter
    and splits the disk, attaching the small cluster to one half."""
    small = rng.normal(loc=[-2.15, 0.0], scale=0.18, size=(25, 2))
    theta = rng.uniform(0, 2 * np.pi, 250)
    r = np.sqrt(rng.uniform(0, 1, 250)) * 1.9
    large = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    X = np.vstack([small, large])
    y = np.array([0] * len(small) + [1] * len(large))
    return X, y


def cut_into_k(X, method, k):
    Z = linkage(X, method=method)
    labels = fcluster(Z, t=k, criterion="maxclust")
    return Z, labels


def section_07_single_link_examples(outdir: Path, show: bool):
    banner("Single-link examples: success vs. chaining", "slide 8")
    print("""
  The lecture shows two qualitative pictures for single link:

    • Two well-separated clusters — single link recovers them.
    • The same kind of data with points filling the gap — single link
      *chains* through the noise, so a 2-cluster cut splits a true
      cluster instead of cutting at the gap.
""")
    X_clear, _ = make_two_blobs_clear(RNG)
    X_bridge, _ = make_bridge(RNG)
    _, lab_clear = cut_into_k(X_clear, "single", 2)
    _, lab_bridge = cut_into_k(X_bridge, "single", 2)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))
    axes[0, 0].scatter(X_clear[:, 0], X_clear[:, 1], s=12, c="#1f77b4")
    axes[0, 0].set_title("Original points  (well separated)")
    axes[0, 1].scatter(X_clear[:, 0], X_clear[:, 1], s=12,
                       c=[CLUSTER_COLORS[i - 1] for i in lab_clear])
    axes[0, 1].set_title("Two clusters  — single link succeeds")
    axes[1, 0].scatter(X_bridge[:, 0], X_bridge[:, 1], s=12, c="#1f77b4")
    axes[1, 0].set_title("Original points  (bridge of noise in the gap)")
    axes[1, 1].scatter(X_bridge[:, 0], X_bridge[:, 1], s=12,
                       c=[CLUSTER_COLORS[i - 1] for i in lab_bridge])
    axes[1, 1].set_title("Two clusters  — chaining through the gap")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Lecture 3, slide 8 — single link examples", fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig05_single_link_examples.png"))
    maybe_show(show)
    print("  Top row: the gap is clean, so the first between-cluster single-link")
    print("  merge happens only after each blob has already been collected.")
    print("  Bottom row: the bridge makes the *inter*-cluster MIN distance small,")
    print("  so the two blobs fuse; the 2-cluster cut is forced to break one blob.")
    return True


def section_08_complete_link_worked(outdir: Path, show: bool):
    banner("MAX — complete link, worked example", "slides 9–10")
    print("""
  Complete link: the distance between two clusters is the distance of the
  two *most distant* points from different clusters.

  Property (slide 9): less prone to chaining, but biased towards
  spherically shaped clusters.
""")
    D, labels = SIX_D, SIX_LABELS
    Z = naive_agglomerative(D, "complete", labels=labels, verbose=True,
                            print_candidates=True)
    ok_slide = check_expected_six("complete", Z)
    Z_scipy = linkage(squareform(D), method="complete")
    Z_sk = sklearn_linkage_matrix(D=D, method="complete")
    ok_sp = compare_trees(Z, Z_scipy, 6, "from-scratch complete", "scipy complete")
    ok_sk = compare_trees(Z, Z_sk, 6, "from-scratch complete", "sklearn complete")

    # The "beats" remarks from the slide, recomputed.
    print("\n  Slide 9 'beats' remarks, recomputed from the matrix:")
    print("    d({3,6}, {4}) = max(d34, d46) = max(0.15, 0.22) = 0.22")
    print("    d({3,6}, {1}) = max(d13, d16) = max(0.22, 0.23) = 0.23   "
          "— 0.22 beats 0.23")
    print("    d({2,5}, {1}) = max(d12, d15) = max(0.24, 0.34) = 0.34")
    print("    d({3,4,6}, {1}) = 0.37,   d({3,4,6}, {2,5}) = 0.39")
    print("    so {2,5}+{1} at 0.34 beats both.")
    print("    final merge: max of the 9 cross pairs = d56 = 0.39")

    X_emb = embed_six_points(D)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    outlines_from_Z(ax := axes[0], X_emb, Z, 6, labels, color="#444444")
    plot_points(ax, X_emb, labels, colors="k",
                title="Nested clusters (complete link)")
    plot_dendro(axes[1], Z, labels, title="Complete-link dendrogram",
                leaf_order=[2, 5, 3, 0, 1, 4])  # 3 6 4 1 2 5
    fig.suptitle("Lecture 3, slide 9 — MAX (complete link) on the 6-point example",
                 fontsize=13, y=1.02)
    ALL_SAVED.append(save_fig(fig, outdir, "fig04_six_points_complete_link.png"))
    maybe_show(show)
    return ok_slide and ok_sp and ok_sk


def section_09_complete_link_examples(outdir: Path, show: bool):
    banner("Complete-link examples: no chaining, spherical bias", "slide 10")
    print("""
  The lecture's two qualitative pictures for complete link:

    • Data with a noisy gap — complete link is less prone to chaining
      and still separates the two clusters.
    • A small cluster next to a large non-elongated (roughly spherical)
      mass — complete link often *breaks* the large cluster, because it
      is biased toward spherically shaped clusters of similar diameter.
""")
    X_bridge, _ = make_two_blobs_with_bridge(RNG)
    X_disk, _ = make_small_and_large_disk(RNG)
    _, lab_bridge = cut_into_k(X_bridge, "complete", 2)
    _, lab_disk = cut_into_k(X_disk, "complete", 2)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))
    axes[0, 0].scatter(X_bridge[:, 0], X_bridge[:, 1], s=12, c="#1f77b4")
    axes[0, 0].set_title("Original points  (bridge of noise)")
    axes[0, 1].scatter(X_bridge[:, 0], X_bridge[:, 1], s=12,
                       c=[CLUSTER_COLORS[i - 1] for i in lab_bridge])
    axes[0, 1].set_title("Two clusters  — complete link resists chaining")
    axes[1, 0].scatter(X_disk[:, 0], X_disk[:, 1], s=12, c="#1f77b4")
    axes[1, 0].set_title("Original points  (tiny cluster + large disk)")
    axes[1, 1].scatter(X_disk[:, 0], X_disk[:, 1], s=12,
                       c=[CLUSTER_COLORS[i - 1] for i in lab_disk])
    axes[1, 1].set_title("Two clusters  — the large disk is split")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Lecture 3, slide 10 — complete link examples", fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig06_complete_link_examples.png"))
    maybe_show(show)
    print("  Top row: MAX ignores the close bridge pairs and looks at the")
    print("  farthest pair, so the two blobs stay apart until the end.")
    print("  Bottom row: the diameter of the large disk is already large,")
    print("  so complete link prefers to bisect it rather than keep it whole")
    print("  and attach the small cluster as the second group.")
    return True


def section_10_average_worked(outdir: Path, show: bool):
    banner("Group average (UPGMA)", "slide 11")
    print("""
  Distance of two clusters is the average of all pairwise distances
  between points in the two clusters (Unweighted Pair Group Method
  using Arithmetic averages):

      d(Ci, Cj) = ( Σ_{x in Ci, y in Cj} ||x − y|| )  /  ( |Ci| · |Cj| )
""")
    D, labels = SIX_D, SIX_LABELS
    Z = naive_agglomerative(D, "average", labels=labels, verbose=True,
                            print_candidates=True)
    ok_slide = check_expected_six("average", Z)

    # Re-do the slide's arithmetic in long form.
    print("\n  Slide 11 arithmetic, written out:")
    print("    {3}+{6}: 0.11          {2}+{5}: 0.14")
    print("    {3,6}+{4}: (0.15 + 0.22)/2 = 0.185")
    print("    {3,4,6}+{2,5}: 6 pairs")
    print("      (0.15 + 0.28 + 0.20 + 0.29 + 0.25 + 0.39)/6")
    print("      = 1.56/6 = 0.26")
    print("    rest+{1}: 5 pairs")
    print("      (0.24 + 0.22 + 0.37 + 0.34 + 0.23)/5 = 1.40/5 = 0.28")

    Z_scipy = linkage(squareform(D), method="average")
    Z_sk = sklearn_linkage_matrix(D=D, method="average")
    ok_sp = compare_trees(Z, Z_scipy, 6, "from-scratch average", "scipy average")
    ok_sk = compare_trees(Z, Z_sk, 6, "from-scratch average", "sklearn average")

    X_emb = embed_six_points(D)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    outlines_from_Z(ax := axes[0], X_emb, Z, 6, labels, color="#444444")
    plot_points(ax, X_emb, labels, colors="k",
                title="Nested clusters (group average)")
    plot_dendro(axes[1], Z, labels, title="Group-average (UPGMA) dendrogram",
                leaf_order=[2, 5, 3, 1, 4, 0])  # 3 6 4 2 5 1
    fig.suptitle("Lecture 3, slide 11 — group average on the 6-point example",
                 fontsize=13, y=1.02)
    ALL_SAVED.append(save_fig(fig, outdir, "fig07_six_points_average_link.png"))
    maybe_show(show)
    return ok_slide and ok_sp and ok_sk


def section_11_centroid_and_inversion(outdir: Path, show: bool):
    banner("Centroid method, and the inversion phenomenon", "slide 12")
    print("""
  Inter-cluster distance can also be the distance between centroids,
  d(Ci, Cj) = ||μ_i − μ_j||.

  Unlike the other hierarchical methods taught in the lecture, the
  distance between the clusters merged at the *next* iteration can
  *decrease* relative to the distance of the clusters merged at the
  previous iteration (slide 12).  The dendrogram is then no longer
  monotonic — this is called an inversion (or a reversal).

  A clean 2-D example with three tight pairs L, R and T:

      L = {(0.0, 0.0), (0.2, 0.0)}      centroid ≈ (0.1, 0)
      R = {(8.0, 0.0), (8.2, 0.0)}      centroid ≈ (8.1, 0)
      T = {(4.3, 6.0), (4.5, 6.0)}      centroid ≈ (4.4, 6)

  After the three pairs form (all at distance 0.2):
      d(R, T) = ||(8.1,0) − (4.4,6)|| ≈ 7.049    ← next merge
      d(L, T) ≈ 7.382
      d(L, R) = 8.0
  Merging R with T gives centroid (6.25, 3), and
      d(L, R∪T) = ||(0.1,0) − (6.25,3)|| ≈ 6.843
  which is *smaller* than 7.049.
""")
    X, labels = CENTROID_POINTS, CENTROID_LABELS
    D = pairwise_euclidean(X)
    Z = naive_agglomerative(D, "centroid", labels=labels, points=X,
                            verbose=True)
    Z_scipy = linkage(X, method="centroid")
    ok = compare_trees(Z, Z_scipy, 6, "from-scratch centroid", "scipy centroid")

    heights = Z[:, 2]
    print("\n  Merge heights:", ", ".join(f"{h:.4f}" for h in heights))
    print("  Successive differences:",
          ", ".join(f"{d:+.4f}" for d in np.diff(heights)))
    inverted = np.any(np.diff(heights) < -1e-12)
    print("  ✓ inversion observed: a later merge is closer than the previous one."
          if inverted else "  ✗ expected an inversion, none found.")

    # The other four lecture methods are monotonic on this same data.
    print("\n  Same points, other linkages — all monotonic (no inversion):")
    for method in ("single", "complete", "average", "ward"):
        Zm = linkage(X, method=method)
        print(f"    {method:10s} heights = {np.round(Zm[:, 2], 3)}    "
              f"min Δ = {np.diff(Zm[:, 2]).min():+.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    ax = axes[0]
    plot_points(ax, X, labels=None, colors="#1f77b4",
                title="Three tight pairs  L, R, T")
    for pts, name, col, offset in (
        (X[0:2], "L", "#1f77b4", (0.0, -0.7)),
        (X[2:4], "R", "#d62728", (0.0, -0.7)),
        (X[4:6], "T", "#2ca02c", (0.55, 0.0)),
    ):
        draw_convex_outline(ax, pts, padding=0.22, edgecolor=col, lw=1.8)
        c = pts.mean(axis=0)
        ax.text(c[0] + offset[0], c[1] + offset[1], name, color=col,
                fontsize=13, fontweight="bold", ha="center", va="center")
    mus = np.array([X[0:2].mean(0), X[2:4].mean(0), X[4:6].mean(0)])
    ax.scatter(mus[:, 0], mus[:, 1], marker="x", c="k", s=60, zorder=6,
               label="centroids")
    ax.set_xlim(-1.5, 9.6)
    ax.set_ylim(-1.8, 7.6)

    ax = axes[1]
    plot_dendro(ax, Z, labels, title="Centroid dendrogram (note the inversion)")
    ax.axhline(heights[-2], color="#d62728", ls="--", lw=0.9, alpha=0.7)
    ax.axhline(heights[-1], color="#d62728", ls="--", lw=0.9, alpha=0.7)
    mid_h = 0.5 * (heights[-1] + heights[-2])
    ax.annotate("inversion:\nnext merge is closer",
                xy=(4.0, mid_h),
                xytext=(0.6, 4.4),
                fontsize=9, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728"))
    fig.suptitle("Lecture 3, slide 12 — centroid linkage can decrease",
                 fontsize=13, y=1.02)
    ALL_SAVED.append(save_fig(fig, outdir, "fig08_centroid_inversion.png"))
    maybe_show(show)
    return ok and inverted


def section_12_ward(outdir: Path, show: bool):
    banner("Ward’s method", "slides 12–13")
    print("""
  Ward’s method merges the two clusters whose union raises the total
  SSE the least:

      d(Ci, Cj) = SSE(Ci ∪ Cj) − SSE(Ci) − SSE(Cj)

  Properties from slide 12:
    • less susceptible to noise and outliers
    • biased towards spherically shaped clusters
    • hierarchical analogue of K-means
    • can be used to initialise K-means

  Slide 13 compares the four nestings (MIN, MAX, group average, Ward)
  on the same six-point example.  Ward and centroid need coordinates;
  we use a classical-MDS embedding of the lecture's proximity matrix
  (2-D error ≈ 0.006) so we can draw the picture, and we also run
  scipy's Ward *directly on the distance matrix* (Lance–Williams),
  which produces the same nesting as the slide.
""")
    D, labels = SIX_D, SIX_LABELS
    X_emb = embed_six_points(D)

    # Ward from the distance matrix (scipy / Lance–Williams) — this is
    # the tree that should match slide 13.
    Z_ward_D = linkage(squareform(D), method="ward")
    print("  Ward on the lecture proximity matrix (Lance–Williams / scipy):")
    members = new_cluster_members(Z_ward_D, 6)
    for k, s in enumerate(members, start=1):
        print(f"    merge {k}: {cluster_name(s, labels)}    "
              f"scipy-distance = {Z_ward_D[k-1, 2]:.4f}    "
              f"ΔSSE = {scipy_ward_to_delta_sse(Z_ward_D[k-1, 2]):.4f}")
    ok_slide = check_expected_six("ward", Z_ward_D)

    # From-scratch Ward on the MDS coordinates, compared to scipy on
    # those same coordinates.  Distances will differ slightly from the
    # matrix-based tree because the embedding is not exact, but the
    # nesting should still match the slide.
    Z_ward_pts = naive_agglomerative(
        pairwise_euclidean(X_emb), "ward", labels=labels, points=X_emb,
        verbose=False)
    Z_ward_pts_scipy = linkage(X_emb, method="ward")
    print("\n  From-scratch Ward uses ΔSSE; scipy stores sqrt(2·ΔSSE).")
    print("  Converted from-scratch distances:",
          np.round([ward_delta_sse_to_scipy(d) for d in Z_ward_pts[:, 2]], 4))
    print("  scipy distances on the same coords:",
          np.round(Z_ward_pts_scipy[:, 2], 4))
    ok_pts = compare_trees(
        Z_ward_pts, Z_ward_pts_scipy, 6,
        "from-scratch Ward (ΔSSE→scipy scale)", "scipy Ward on MDS coords",
        distance_xform=ward_delta_sse_to_scipy)

    # sklearn Ward on the MDS coords
    Z_sk = sklearn_linkage_matrix(X=X_emb, method="ward")
    ok_sk = compare_trees(
        Z_ward_pts, Z_sk, 6,
        "from-scratch Ward (ΔSSE→scipy scale)", "sklearn Ward on MDS coords",
        distance_xform=ward_delta_sse_to_scipy)

    # --- Four-panel nesting, slide 13 ---
    methods = [
        ("single", "MIN — single link", linkage(squareform(D), "single")),
        ("complete", "MAX — complete link", linkage(squareform(D), "complete")),
        ("average", "Group average", linkage(squareform(D), "average")),
        ("ward", "Ward’s method", Z_ward_D),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0))
    for ax, (key, title, Z) in zip(axes.ravel(), methods):
        outlines_from_Z(ax, X_emb, Z, 6, labels, color="#444444")
        plot_points(ax, X_emb, labels, colors="k", title=title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Lecture 3, slide 13 — four linkages on the same 6 points",
                 fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig09_six_points_four_linkages.png"))
    maybe_show(show)

    # --- Noise / outliers: Ward vs. single link ---
    print("\n  Property: Ward is less susceptible to noise and outliers.")
    print("  Two tight blobs plus a far outlier.  In single link the two")
    print("  blobs are closer to each other than either is to the outlier,")
    print("  so a 2-cluster cut isolates the outlier and *fuses the two")
    print("  real clusters*.  Ward's SSE criterion keeps the two blobs")
    print("  and attaches the outlier to the nearer one.")
    rng = np.random.default_rng(SEED)
    blob_a = rng.normal([-2.0, 0.0], 0.28, size=(50, 2))
    blob_b = rng.normal([2.0, 0.0], 0.28, size=(50, 2))
    outlier = np.array([[0.0, 2.8]])
    X_out = np.vstack([blob_a, blob_b, outlier])

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    axes[0].scatter(X_out[:, 0], X_out[:, 1], s=22, c="#1f77b4")
    axes[0].scatter(outlier[:, 0], outlier[:, 1], s=80, c="k", marker="*")
    axes[0].set_title("Two blobs + outlier (*)")
    for ax, method, title in (
        (axes[1], "single", "Single link, K=2\n(isolates the outlier, fuses the blobs)"),
        (axes[2], "ward", "Ward, K=2\n(keeps the two blobs)"),
    ):
        _, lab = cut_into_k(X_out, method, 2)
        ax.scatter(X_out[:, 0], X_out[:, 1], s=22,
                   c=[CLUSTER_COLORS[i - 1] for i in lab])
        ax.set_title(title)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Ward vs. single link in the presence of an outlier",
                 fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig10_ward_vs_outliers.png"))
    maybe_show(show)

    # --- Ward as a K-means initialisation ---
    print("\n  Property: Ward is a hierarchical analogue of K-means and can")
    print("  be used to initialise K-means.  On a slightly overlapping")
    print("  3-blob problem we compare random init vs. Ward-centroid init.")
    X_b, y_b = make_blobs(n_samples=300, centers=3, cluster_std=1.15,
                          random_state=SEED)
    Z_w = linkage(X_b, method="ward")
    ward_lab = fcluster(Z_w, t=3, criterion="maxclust")
    # centroids of the Ward partition, in a stable order
    ward_centroids = np.array([X_b[ward_lab == c].mean(axis=0)
                               for c in sorted(np.unique(ward_lab))])
    km_random = KMeans(n_clusters=3, init="random", n_init=1,
                       random_state=0).fit(X_b)
    km_ward = KMeans(n_clusters=3, init=ward_centroids, n_init=1).fit(X_b)
    print(f"    K-means SSE, random init (n_init=1): {km_random.inertia_:.2f}")
    print(f"    K-means SSE, Ward-centroid init:     {km_ward.inertia_:.2f}")
    print(f"    Ward partition SSE (before K-means): "
          f"{sum(sse(X_b[ward_lab == c]) for c in np.unique(ward_lab)):.2f}")
    print("    Starting at the Ward centroids, K-means only fine-tunes")
    print("    the assignment (hierarchical merges stay final; K-means")
    print("    is allowed to reassign points — see slide 15).")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    titles_labs = [
        ("Ward 3-cluster cut (the init)", ward_lab),
        ("K-means, random init", km_random.labels_ + 1),
        ("K-means, Ward-centroid init", km_ward.labels_ + 1),
    ]
    for ax, (title, lab) in zip(axes, titles_labs):
        ax.scatter(X_b[:, 0], X_b[:, 1], s=10,
                   c=[CLUSTER_COLORS[(i - 1) % len(CLUSTER_COLORS)] for i in lab])
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Ward as a hierarchical analogue / initialisation of K-means",
                 fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig11_ward_initialises_kmeans.png"))
    maybe_show(show)
    return ok_slide and ok_pts and ok_sk


def section_13_cut_dendrogram(outdir: Path, show: bool):
    banner("Cutting the dendrogram to choose K", "slide 15 (and implied throughout)")
    print("""
  A benefit of hierarchical clustering (slide 15): there is no need to
  set the number of clusters a priori.  For some applications, though,
  we still have to decide on K eventually.  That decision is a
  *horizontal cut* of the dendrogram: every merge below the cut is
  kept, and the remaining connected pieces are the clusters.

  On the A–G grid example (single link):
    cut just below 6   →  K=2   {A,B} | {C,D,E,F,G}
    cut just below 5   →  K=3   {A,B} | {F,G} | {C,D,E}
    cut just below 4   →  K=4   {A,B} | {F} | {G} | {C,D,E}
    cut just below 3   →  K=5   {A,B} | {F} | {G} | {C} | {D,E}
""")
    X, labels = GRID_POINTS, GRID_LABELS
    Z = linkage(X, method="single")
    fig = plt.figure(figsize=(12.8, 8.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    plot_dendro(ax, Z, labels, title="Single-link dendrogram of A–G",
                leaf_order=[0, 1, 5, 6, 3, 4, 2])  # A B F G D E C
    for h, col, k in ((5.5, "#d62728", 2), (4.5, "#2ca02c", 3), (3.5, "#9467bd", 4)):
        ax.axhline(h, color=col, ls="--", lw=1.2, label=f"cut for K={k}")
    ax.legend(fontsize=8, loc="upper right")

    for col_i, (k, col) in enumerate(((2, "#d62728"), (3, "#2ca02c"), (4, "#9467bd"))):
        ax = fig.add_subplot(gs[1, col_i])
        lab = fcluster(Z, t=k, criterion="maxclust")
        colors = [CLUSTER_COLORS[i - 1] for i in lab]
        plot_points(ax, X, labels, colors=colors, title=f"K = {k}")
        groups = defaultdict(list)
        for name, c in zip(labels, lab):
            groups[c].append(name)
        parts = " | ".join("{" + ",".join(v) + "}" for v in groups.values())
        print(f"  K={k}: {parts}")
        ax.set_xlim(-1.8, 9.2)
        ax.set_ylim(-1.5, 13.2)
    fig.suptitle("Cutting the A–G dendrogram into K clusters", fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig12_cut_dendrogram.png"))
    maybe_show(show)
    return True


def section_14_complexity():
    banner("Time and space complexity of the naive algorithm", "slide 14")
    print("""
  Space:  O(n²),  n = number of items.
          If the distance is symmetric, n²/2 distances are stored.

  Time:   computing the similarity matrix the first time is O(n²).
          In iteration i (i = 1..n-1), with m = n − i + 1 clusters left:
              looking for the min / max in the matrix   O(m²)
              updating the similarity matrix            O(m)
          Overall:  O(n³).

  The lecture notes that the time can be reduced if a different data
  structure is used instead of the raw matrix (scipy does this; the
  from-scratch code in this script is the naive matrix algorithm).
""")
    # Empirical timings: naive single-link vs. scipy
    print("  Empirical times (single link, Euclidean, seconds):")
    print(f"    {'n':>6}  {'naive O(n³)':>14}  {'scipy':>10}  "
          f"{'naive / n³':>12}  {'n²/2 stored':>12}")
    sizes = [20, 40, 60, 80]
    ratios = []
    rng = np.random.default_rng(SEED)
    for n in sizes:
        X = rng.normal(size=(n, 2))
        D = pairwise_euclidean(X)
        t0 = time.perf_counter()
        naive_agglomerative(D, "single", points=X, verbose=False)
        t_naive = time.perf_counter() - t0
        t0 = time.perf_counter()
        linkage(X, method="single")
        t_scipy = time.perf_counter() - t0
        ratio = t_naive / (n ** 3) * 1e9
        ratios.append(ratio)
        print(f"    {n:6d}  {t_naive:14.4f}  {t_scipy:10.4f}  "
              f"{ratio:12.3f}  {n * (n - 1) // 2:12d}")
    print("  (naive / n³ stays roughly constant, as a cubic algorithm should.)")
    print("  scipy is much faster: it does not scan a dense matrix from")
    print("  scratch at every iteration.")
    return True


def section_15_summary_and_finality(outdir: Path, show: bool):
    banner("Summary: benefits and shortcomings", "slide 15")
    print("""
  Benefits
    • No need to set K a priori — but some applications still have to
      choose K eventually (we did that by cutting the dendrogram).
    • Hierarchical clusters correspond to real-life phenomena, e.g.
      biological taxonomies of species.

  Shortcomings
    • No global objective function is optimised (slide 4).
    • Different methods have different properties: single link is
      sensitive to noise between clusters (chaining); complete link
      may break clusters because it often results in spherical shapes.
    • Once two clusters are merged, it is final — unlike during K-means,
      which can reassign a point in a later iteration.

  The last point, on the A–G data.  After a single-link 2-cluster cut,
  A and B are locked in their own cluster even though geometrically
  they sit next to G; K-means is free to move them into the larger
  group if that lowers SSE, and (on this data) it does.
""")
    X, labels = GRID_POINTS, GRID_LABELS
    Z = linkage(X, method="single")
    hier = fcluster(Z, t=2, criterion="maxclust")
    km = KMeans(n_clusters=2, random_state=SEED, n_init=10).fit(X)

    def named(pred):
        groups = defaultdict(list)
        for lb, c in zip(labels, pred):
            groups[int(c)].append(lb)
        return " | ".join("{" + ",".join(v) + "}" for v in groups.values())

    print(f"  Hierarchical (single, K=2): {named(hier)}")
    print(f"    SSE = {sum(sse(X[hier == c]) for c in np.unique(hier)):.3f}")
    print(f"  K-means (K=2):              {named(km.labels_)}")
    print(f"    SSE = {km.inertia_:.3f}")
    print("  Hierarchical cannot undo the early A+B merge.  K-means can")
    print("  reassign A and B.  That is the 'merges are final' shortcoming.")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    plot_points(axes[0], X, labels,
                colors=[CLUSTER_COLORS[i - 1] for i in hier],
                title="Single-link K=2  (A,B locked together)")
    plot_points(axes[1], X, labels,
                colors=[CLUSTER_COLORS[i] for i in km.labels_],
                title="K-means K=2  (points may be reassigned)")
    for ax in axes:
        ax.set_xlim(-1.8, 9.2)
        ax.set_ylim(-1.5, 13.2)
    fig.suptitle("Slide 15 — a merge, once made, is final", fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig13_merges_are_final.png"))
    maybe_show(show)
    return True


def section_16_library_summary():
    banner("From-scratch vs. scipy vs. sklearn — summary",
           "comparison throughout")
    print("""
  Tools used, matching the lecture methods:

    scipy.cluster.hierarchy.linkage     'single' | 'complete' | 'average'
                                        | 'centroid' | 'ward'
    scipy.cluster.hierarchy.dendrogram  plot the tree
    scipy.cluster.hierarchy.fcluster    cut the tree into K clusters
    sklearn.cluster.AgglomerativeClustering
                                        linkage='single' | 'complete'
                                        | 'average' | 'ward'
                                        (sklearn has no centroid linkage)

  On every lecture example the from-scratch merges were checked against
  these libraries.  Two conventions to remember:

    • Ward distances: this script (and slide 6) report ΔSSE;
      scipy / sklearn report sqrt(2 · ΔSSE).  The *tree* is the same.
    • Tie-breaking: when two pairs have the same d, the naive code
      prefers the pair whose union is larger, then lower indices.  That
      matched the lecture's 0.15 single-link tie on the six-point example,
      and matched scipy on that data.
""")
    return True



def section_17_silhouette(outdir: Path, show: bool):
    banner("The silhouette coefficient — judging a cut",
           "textbook cluster validity (Tan, Steinbach & Kumar); not on the slides")
    print("""
  Lecture 3 shows how to *cut* the dendrogram at a chosen K, but does
  not give a numeric score for that cut.  A standard textbook measure
  for that job is the silhouette coefficient (Tan, Steinbach & Kumar).

  For each point i:
      aᵢ  =  mean distance to the other points in its own cluster
             (how tight the cluster is around i)
      bᵢ  =  smallest, over the other clusters, of the mean distance
             from i to the points of that cluster
             (how far i is from the nearest other cluster)
      sᵢ  =  (bᵢ − aᵢ) / max(aᵢ, bᵢ)

  sᵢ is near +1 when i sits in a tight cluster far from the others,
  near 0 when it sits on a boundary, and negative when it is closer
  to another cluster than to its own.  A singleton has sᵢ = 0
  (sklearn's convention).  The overall score s is the mean of the sᵢ.
  It is undefined for K = 1 (no bᵢ) and for K = n (no aᵢ).

  Distances use the same point metric as the clustering (Euclidean
  in the figures below).
""")
    # --- Well-separated blobs: silhouette should peak at the true K -----
    X, y = make_blobs(n_samples=150, centers=3, cluster_std=0.55,
                      random_state=SEED, center_box=(-6, 6))
    methods = ("single", "complete", "average", "ward")
    method_names = {"single": "MIN", "complete": "MAX",
                    "average": "Group Average", "ward": "Ward"}
    # Check the textbook implementation against sklearn on this data.
    Z_w = linkage(X, method="ward")
    lab3 = fcluster(Z_w, t=3, criterion="maxclust")
    ours = silhouette_samples_textbook(X, lab3)
    ref = sk_sil_samples(X, lab3, metric="euclidean")
    ok = ours is not None and np.allclose(ours, ref, atol=1e-10)
    print(f"  Textbook sᵢ vs sklearn, Ward K=3 on 3 blobs: "
          f"{'match' if ok else 'MISMATCH'}"
          f"  (s = {float(np.mean(ours)):.3f})")
    if not ok:
        return False

    print("  Silhouette vs K (3 well-separated blobs, Euclidean):")
    print(f"    {'K':>3}  " + "  ".join(f"{method_names[m]:>14}" for m in methods))
    scores = {m: [] for m in methods}
    ks = list(range(2, 9))
    for k in ks:
        row = f"    {k:3d}  "
        for m in methods:
            Z = linkage(X, method=m)
            lab = fcluster(Z, t=k, criterion="maxclust")
            s = silhouette_score_textbook(X, lab)
            scores[m].append(s)
            row += f"{s:14.3f}  "
        print(row)
    print("  The score peaks at K = 3 for every method — the true number")
    print("  of blobs.  That is the usual (and intended) use of silhouette:")
    print("  scan K and pick the cut with the largest s.")

    # fig14: scatter + classic bars at the natural K
    palette = OKABE_ITO
    # Remap fcluster labels 1..K to 0..K-1 in size order for stable colours
    order = np.argsort([-np.sum(lab3 == c) for c in np.unique(lab3)])
    remap = {int(np.unique(lab3)[i]): j for j, i in enumerate(order)}
    lab_plot = np.array([remap[int(c)] for c in lab3])
    colors = [palette[c] for c in lab_plot]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4),
                             gridspec_kw={"width_ratios": [1.0, 1.15]})
    axes[0].scatter(X[:, 0], X[:, 1], s=36, c=colors,
                    edgecolors="k", linewidths=0.3, zorder=3)
    axes[0].set_title("3 blobs, Ward, K = 3")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].grid(True, alpha=0.3)
    mean_s = float(np.mean(ours))
    plot_silhouette_bars(axes[1], ours, lab_plot, palette,
                         title=f"Silhouette plot   $s$ = {mean_s:.3f}")
    fig.suptitle("Silhouette coefficient — a well-separated 3-blob cut",
                 fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig14_silhouette_plot.png"))
    maybe_show(show)

    # fig15: s vs K, plus three silhouette plots for Ward at K = 2, 3, 4
    fig = plt.figure(figsize=(12.8, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.15], hspace=0.38, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    markers = {"single": "o", "complete": "s", "average": "D", "ward": "^"}
    for m in methods:
        ax.plot(ks, scores[m], marker=markers[m], lw=2, ms=8,
                color=palette[methods.index(m)], label=method_names[m])
    ax.axvline(3, color="#888", ls=":", lw=1.2)
    ax.set_xticks(ks)
    ax.set_xlabel("K  (number of clusters in the cut)")
    ax.set_ylabel("mean silhouette  $s$")
    ax.set_title("Silhouette vs K — peak at the true number of blobs")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim(0.15, 0.85)
    for col, k in enumerate((2, 3, 4)):
        axb = fig.add_subplot(gs[1, col])
        labk = fcluster(Z_w, t=k, criterion="maxclust")
        sk = silhouette_samples_textbook(X, labk)
        # colour by cluster id (0..K-1)
        ids = np.unique(labk)
        remap = {int(c): i for i, c in enumerate(ids)}
        labp = np.array([remap[int(c)] for c in labk])
        plot_silhouette_bars(axb, sk, labp, palette,
                             title=f"Ward, K = {k}   $s$ = {float(np.mean(sk)):.3f}")
    fig.suptitle("Choosing K with the silhouette coefficient", fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig15_silhouette_vs_K.png"))
    maybe_show(show)

    # fig16: two long, parallel strands (evenly spaced, small noise),
    # the same "shape" idea as the lecture / GUI preset.  Nearest
    # neighbours run along each strand, so MIN recovers both shapes.
    rng = np.random.default_rng(0)
    n, length, gap, noise = 24, 7.0, 1.15, 0.08
    t = np.linspace(-length / 2, length / 2, n)
    A = np.column_stack([np.full(n, -gap / 2) + rng.normal(0, noise, n),
                         t + rng.normal(0, noise, n)])
    B = np.column_stack([np.full(n, +gap / 2) + rng.normal(0, noise, n),
                         t + rng.normal(0, noise, n)])
    Xe = np.vstack([A, B])
    ye = np.array([0] * n + [1] * n)
    print("""
  A caveat, on two long, parallel clusters (the 'shape' idea from the
  lecture).  MIN walks along each strand and recovers both shapes
  (ARI = 1).  MAX cuts straight across, because it favours compact
  groups (ARI near 0).  Silhouette, which rewards tight, separated
  clusters, gives MAX the *higher* score — it disagrees with the
  geometrically correct cut.  Use silhouette to compare compact
  partitions; do not treat it as a universal 'truth' score.
""")
    print("  Elongated pair, K = 2:")
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4),
                             gridspec_kw={"width_ratios": [1.0, 1.2],
                                          "wspace": 0.32, "hspace": 0.32})
    caveat_ok = True
    for row, method in enumerate(("single", "complete")):
        Z = linkage(Xe, method=method)
        lab = fcluster(Z, t=2, criterion="maxclust")
        s = silhouette_score_textbook(Xe, lab)
        ari = float(adjusted_rand_score(ye, lab))
        ids = np.unique(lab)
        remap = {int(c): i for i, c in enumerate(ids)}
        labp = np.array([remap[int(c)] for c in lab])
        colors = [palette[c] for c in labp]
        axes[row, 0].scatter(Xe[:, 0], Xe[:, 1], s=36, c=colors,
                             edgecolors="k", linewidths=0.3, zorder=3)
        axes[row, 0].set_aspect("equal", adjustable="box")
        axes[row, 0].set_xlim(-3.2, 3.2)
        axes[row, 0].set_ylim(-4.2, 4.2)
        axes[row, 0].grid(True, alpha=0.3)
        axes[row, 0].set_title(f"{method_names[method]}, K = 2   "
                               f"ARI = {ari:+.2f}   $s$ = {s:.3f}")
        samples = silhouette_samples_textbook(Xe, lab)
        plot_silhouette_bars(axes[row, 1], samples, labp, palette,
                             title=f"{method_names[method]} silhouette")
        print(f"    {method_names[method]:>14}:  s = {s:.3f}   ARI = {ari:+.3f}")
        if method == "single" and ari < 0.99:
            caveat_ok = False
        if method == "complete" and s <= silhouette_score_textbook(
                Xe, fcluster(linkage(Xe, "single"), t=2, criterion="maxclust")):
            caveat_ok = False
    fig.suptitle("Silhouette favours compact clusters — it can disagree with shape",
                 fontsize=13)
    ALL_SAVED.append(save_fig(fig, outdir, "fig16_silhouette_vs_shape.png"))
    maybe_show(show)
    if not caveat_ok:
        print("  WARNING: the elongated-pair example did not show the expected pattern.")
        return False
    print("  MIN recovers the two long clusters (ARI = 1) but has the lower")
    print("  silhouette; MAX cuts across them and scores higher on s.")
    return True


def main():
    global OUTDIR, SHOW
    parser = argparse.ArgumentParser(
        description="Lecture 3 demo: Hierarchical Clustering (094700)")
    parser.add_argument("--show", action="store_true",
                        help="open figure windows in addition to saving PNGs")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                        help="directory for saved figures "
                             "(default: lec3_figures/ next to this script)")
    args = parser.parse_args()

    OUTDIR = args.outdir
    SHOW = args.show
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("  094700  Introduction to Data Science and Engineering")
    print("  Lecture 3 — Hierarchical Clustering")
    print("  Lecturer: Dr. Tomer Harari Hamam")
    print("=" * 74)
    print(f"  figures → {OUTDIR.resolve()}")
    print(f"  seed    → {SEED}")

    results = {}
    results["01 agglomerative vs divisive"] = section_01_agglomerative_vs_divisive()
    results["02 2-D grid example"] = section_02_grid_example(OUTDIR, SHOW)
    results["03 local vs global objective"] = section_03_objective()
    results["04 basic algorithm (3 points)"] = section_04_basic_algorithm(OUTDIR, SHOW)
    results["05 five distance measures"] = section_05_distance_measures()
    results["06 single-link worked example"] = section_06_single_link_worked(OUTDIR, SHOW)
    results["07 single-link chaining"] = section_07_single_link_examples(OUTDIR, SHOW)
    results["08 complete-link worked example"] = section_08_complete_link_worked(OUTDIR, SHOW)
    results["09 complete-link spherical bias"] = section_09_complete_link_examples(OUTDIR, SHOW)
    results["10 group average (UPGMA)"] = section_10_average_worked(OUTDIR, SHOW)
    results["11 centroid inversion"] = section_11_centroid_and_inversion(OUTDIR, SHOW)
    results["12 Ward’s method"] = section_12_ward(OUTDIR, SHOW)
    results["13 cutting the dendrogram"] = section_13_cut_dendrogram(OUTDIR, SHOW)
    results["14 time and space complexity"] = section_14_complexity()
    results["15 summary / merges are final"] = section_15_summary_and_finality(OUTDIR, SHOW)
    results["16 library comparison"] = section_16_library_summary()
    results["17 silhouette coefficient"] = section_17_silhouette(OUTDIR, SHOW)

    print("\n" + "=" * 74)
    print("  Results")
    print("=" * 74)
    all_ok = True
    for name, ok in results.items():
        print(f"  {'✓' if ok else '✗'}  {name}")
        all_ok = all_ok and bool(ok)
    print()
    print(f"  {'All checks passed.' if all_ok else 'Some checks failed — see the log above.'}")
    print(f"  {len(ALL_SAVED)} figures saved in {OUTDIR.resolve()}:")
    for p in ALL_SAVED:
        print(f"    {p}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
