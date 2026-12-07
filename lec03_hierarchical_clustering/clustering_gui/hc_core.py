"""
Core logic for the Lecture 3 hierarchical-clustering GUI (094700, Technion).

Everything here is plain numpy/scipy/sklearn/matplotlib, with no Dash, so it
can be tested on its own (see tests/test_app.py).

Notation follows Lecture 3, slide 6:
    MIN (single link)           d(Ci,Cj) = min ||x - y||
    MAX (complete link)         d(Ci,Cj) = max ||x - y||
    Group average               d(Ci,Cj) = 1/(|Ci||Cj|) sum sum ||x - y||
    Distance between centroids  d(Ci,Cj) = ||mu_i - mu_j||
    Ward's method               d(Ci,Cj) = SSE(Ci u Cj) - SSE(Ci) - SSE(Cj)
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

# ---------------------------------------------------------------------------
# Names (slide 6 wording)
# ---------------------------------------------------------------------------
LINKAGES = ["single", "complete", "average", "centroid", "ward"]
LINKAGE_LABEL = {
    "single": "MIN (single link)",
    "complete": "MAX (complete link)",
    "average": "Group Average",
    "centroid": "Centroid",
    "ward": "Ward",
}
LINKAGE_SHORT = {
    "single": "MIN", "complete": "MAX", "average": "Group Avg",
    "centroid": "Centroid", "ward": "Ward",
}
# Names on the method tiles (slide-6 table names) + a compact description.
LINKAGE_SHORT_NAME = {
    "single": "MIN", "complete": "MAX", "average": "Group Average",
    "centroid": "Centroid", "ward": "Ward",
}
LINKAGE_TILE_DESC = {
    "single": "closest pair",
    "complete": "farthest pair",
    "average": "mean of all pairs",
    "centroid": "distance of means μ",
    "ward": "increase in SSE",
}
# Formula and "In words" column of the slide-6 table, verbatim where possible.
LINKAGE_FORMULA = {
    "single": ("d(Ci, Cj) = min over x∈Ci, y∈Cj of ‖x − y‖",
               "Closest pair, one point from each cluster"),
    "complete": ("d(Ci, Cj) = max over x∈Ci, y∈Cj of ‖x − y‖",
                 "Farthest pair, one point from each cluster"),
    "average": ("d(Ci, Cj) = 1 / (|Ci|·|Cj|) · Σx∈Ci Σy∈Cj ‖x − y‖",
                "Mean over all |Ci|·|Cj| pairs"),
    "centroid": ("d(Ci, Cj) = ‖μi − μj‖",
                 "Distance between the cluster means μ (their centers)"),
    "ward": ("d(Ci, Cj) = SSE(Ci ∪ Cj) − SSE(Ci) − SSE(Cj),  SSE(C) = Σx∈C ‖x − μC‖²",
             "How much the merge raises the total SSE"),
}
# Row names exactly as in the slide-6 table (used in tooltips / README).
TABLE_NAME = {
    "single": "MIN (single link)", "complete": "MAX (complete link)",
    "average": "Group average", "centroid": "Distance between centroids",
    "ward": "Ward's method",
}
# Silhouette coefficient (Tan, Steinbach & Kumar). Not on the Lecture 3
# slides; it is the textbook cluster-validity measure used to judge a cut.
SILHOUETTE_FORMULA = (
    "sᵢ = (bᵢ − aᵢ) / max(aᵢ, bᵢ)",
    "aᵢ = mean distance to the rest of its own cluster;  "
    "bᵢ = smallest mean distance to another cluster;  "
    "s = mean of sᵢ.  A singleton has sᵢ = 0.  Undefined when K = 1 or K = n.",
)
METRICS = ["euclidean", "cityblock", "cosine"]
METRIC_LABEL = {"euclidean": "Euclidean", "cityblock": "Manhattan", "cosine": "Cosine"}
EUCLID_ONLY = {"centroid", "ward"}

SHAPES = ["blobs", "aniso", "moons", "circles"]
SHAPE_LABEL = {
    "blobs": "Blobs (round)",
    "aniso": "Elongated blobs",
    "moons": "Two moons",
    "circles": "Concentric circles",
}

# Server-side caps, matching the on-screen sliders. Applied even if a
# client tampers with a callback payload (public multi-user deploy).
N_MIN, N_MAX = 10, 300
K_MIN, K_MAX = 1, 6
SPREAD_MIN, SPREAD_MAX = 0.1, 2.5
OUTLIER_MIN, OUTLIER_MAX = 0.0, 20.0
SEED_MIN, SEED_MAX = 0, 999_999
ANCHOR_ABS_MAX = 100.0

# Okabe–Ito (colorblind-safe) first, then Paul Tol "muted" extras.
# (Okabe-Ito yellow #F0E442 is last: it is hard to see on white projectors.)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
           "#D55E00", "#332288", "#882255", "#117733", "#44AA99",
           "#999933", "#AA4499", "#88CCEE", "#661100", "#F0E442"]
SINGLETON_GRAY = "#B8B8B8"
HIGHLIGHT = "#000000"
TRUE_SYMBOLS = ["circle", "square", "diamond", "triangle-up", "pentagon",
                "star", "hexagon", "triangle-down"]
MPL_SYMBOLS = ["o", "s", "D", "^", "p", "*", "h", "v"]
OUTLIER_LABEL = -1


def effective_metric(method: str, metric: str) -> str:
    """Centroid and Ward are defined with Euclidean distance (means / SSE)."""
    return "euclidean" if method in EUCLID_ONLY else metric


def cache_key(method: str, metric: str) -> str:
    return f"{method}|{effective_metric(method, metric)}"


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
@dataclass
class DataParams:
    n: int = 60
    k: int = 3
    spread: float = 0.8
    shape: str = "blobs"
    outlier_pct: float = 5.0
    seed: int = 42
    # Manual cluster centres ("anchors"), one [x, y] per true cluster, or
    # None for the automatic, seed-based centres.
    centers: list | None = None


def _clip_int(value, lo, hi, default):
    try:
        if value is None:
            return default
        return int(min(max(int(round(float(value))), lo), hi))
    except (TypeError, ValueError, OverflowError):
        return default


def _clip_float(value, lo, hi, default):
    try:
        if value is None:
            return default
        v = float(value)
        if not np.isfinite(v):
            return default
        return float(min(max(v, lo), hi))
    except (TypeError, ValueError, OverflowError):
        return default


def clamp_params(p: DataParams) -> DataParams:
    """Clamp data-generation settings to the UI ranges (server-side guard)."""
    from dataclasses import replace
    n = _clip_int(p.n, N_MIN, N_MAX, 60)
    k = _clip_int(p.k, K_MIN, K_MAX, 3)
    spread = _clip_float(p.spread, SPREAD_MIN, SPREAD_MAX, 0.8)
    outlier_pct = _clip_float(p.outlier_pct, OUTLIER_MIN, OUTLIER_MAX, 5.0)
    seed = _clip_int(p.seed, SEED_MIN, SEED_MAX, 42)
    shape = p.shape if p.shape in SHAPES else "blobs"
    centers = p.centers
    if centers is not None:
        try:
            arr = np.asarray(centers, float).reshape(-1, 2)
            arr = np.nan_to_num(arr, nan=0.0, posinf=ANCHOR_ABS_MAX,
                                neginf=-ANCHOR_ABS_MAX)
            arr = np.clip(arr, -ANCHOR_ABS_MAX, ANCHOR_ABS_MAX)
            centers = arr.tolist()
        except (TypeError, ValueError):
            centers = None
    return replace(p, n=n, k=k, spread=spread, outlier_pct=outlier_pct,
                   seed=seed, shape=shape, centers=centers)


def generate_data(p: DataParams):
    """Returns X (n,2) and y (n,) with outliers labelled OUTLIER_LABEL (-1)."""
    X, y, _ = _generate(p)
    return X, y


def auto_centers(p: DataParams) -> np.ndarray:
    """The centres Auto mode uses for these settings (one row per true
    cluster). Putting manual anchors exactly here reproduces Auto's data."""
    from dataclasses import replace
    return _generate(replace(p, centers=None))[2]


def _generate(p: DataParams):
    """Returns X, y and the cluster centres actually used.

    'spread' is a noise level: std of each blob (blobs are ~5 units apart),
    or the radial / perpendicular noise for moons and circles (scaled so the
    same slider value looks comparably 'messy' across shapes).

    Centres ("anchors"):
      blobs / elongated: the centre of each blob;
      two moons:         the mean of each moon (the moon is shifted there);
      circles:           the centre of each ring (auto: all at the origin,
                         i.e. concentric; manual rings can be moved apart).
    The random draws are the same in Auto and Manual mode, so the seed still
    controls the scatter around the anchors.
    """
    p = clamp_params(p)
    rng = np.random.default_rng(int(p.seed))
    n = int(p.n)
    n_out = int(round(n * float(p.outlier_pct) / 100.0))
    n_in = max(n - n_out, 2)
    n_out = n - n_in
    k = max(1, int(p.k))
    s = float(p.spread)
    kc = true_cluster_count(p)
    manual = None
    if p.centers is not None:
        manual = np.asarray(p.centers, float).reshape(-1, 2)
        if len(manual) != kc:
            raise ValueError(f"need {kc} centres, got {len(manual)}")

    def split(total, parts):
        base = np.full(parts, total // parts)
        base[: total % parts] += 1
        return base

    if p.shape in ("blobs", "aniso"):
        # Centers on a jittered circle so clusters never sit on top of each other
        ang = 2 * np.pi * np.arange(k) / k + rng.uniform(0, 2 * np.pi)
        radius = 0 if k == 1 else 2.6 * k / np.pi + 1.5
        centers = np.c_[radius * np.cos(ang), radius * np.sin(ang)]
        centers += rng.normal(0, 0.4, size=centers.shape)
        if manual is not None:
            centers = manual
        sizes = split(n_in, k)
        Xs, ys = [], []
        for c in range(k):
            pts = rng.normal(0, s, size=(sizes[c], 2))
            if p.shape == "aniso":
                theta = rng.uniform(0, np.pi)
                R = np.array([[np.cos(theta), -np.sin(theta)],
                              [np.sin(theta), np.cos(theta)]])
                pts = (pts * np.array([2.6, 0.45])) @ R.T
            Xs.append(pts + centers[c])
            ys.append(np.full(sizes[c], c))
        X, y = np.vstack(Xs), np.concatenate(ys)
    elif p.shape == "moons":
        X, y = make_moons(n_samples=n_in, noise=0.12 * s,
                          random_state=int(rng.integers(0, 2**31 - 1)))
        X = X * 4.0
        centers = np.array([X[y == c].mean(axis=0) for c in range(2)])
        if manual is not None:          # slide each moon onto its anchor
            for c in range(2):
                X[y == c] += manual[c] - centers[c]
            centers = manual
    elif p.shape == "circles":
        centers = np.zeros((k, 2)) if manual is None else manual
        sizes = split(n_in, k)
        Xs, ys = [], []
        for c in range(k):
            r = 2.0 + 2.2 * c
            t = rng.uniform(0, 2 * np.pi, sizes[c])
            rr = r + rng.normal(0, 0.25 * s, sizes[c])
            Xs.append(np.c_[rr * np.cos(t), rr * np.sin(t)] + centers[c])
            ys.append(np.full(sizes[c], c))
        X, y = np.vstack(Xs), np.concatenate(ys)
    else:
        raise ValueError(f"unknown shape {p.shape}")

    if n_out > 0:
        lo, hi = X.min(axis=0), X.max(axis=0)
        pad = 0.25 * (hi - lo)
        Xo = rng.uniform(lo - pad, hi + pad, size=(n_out, 2))
        X = np.vstack([X, Xo])
        y = np.concatenate([y, np.full(n_out, OUTLIER_LABEL)])

    # Shuffle so point index carries no information
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    # Cosine distance is undefined at the origin; nudge any exact zero.
    zero = np.linalg.norm(X, axis=1) < 1e-9
    X[zero] += 1e-6
    return X.astype(float), y.astype(int), np.asarray(centers, float)


def true_cluster_count(p: DataParams) -> int:
    return 2 if p.shape == "moons" else max(1, int(p.k))


# ---------------------------------------------------------------------------
# Prepared teaching presets
# ---------------------------------------------------------------------------
# Five fixed, seeded datasets that make one point about a cluster distance
# (or about Centroid inversion). Used by the "Prepared examples" tiles in
# the GUI. Coordinates are generated here so tests can check the claims
# without going through Dash.

PRESET_IDS = ("chaining", "outliers", "shape", "spread", "inversion")
SHAPE_VARIANTS = ("elongated", "moons")

# Tile labels and the projector "What to look for" notes.
PRESET_META = {
    "chaining": dict(
        title="Chaining — a weakness of MIN",
        short="1 · Chaining",
        tile_desc="weakness of MIN",
        method="single",
        k=2,
        n_true=2,
        note=("What to look for: MIN follows the thin bridge and fuses the two "
              "blobs, so a K = 2 cut has to break one of them. Switch to MAX, "
              "Group Average or Ward — they ignore the bridge and split the "
              "blobs correctly."),
    ),
    "outliers": dict(
        title="Outliers — a weakness of MAX",
        short="2 · Outliers",
        tile_desc="weakness of MAX",
        method="complete",
        k=2,
        n_true=2,
        note=("What to look for: at K = 2, MAX often isolates a far-away point "
              "instead of splitting the two compact clusters. Try K = 3: MAX "
              "may still give an outlier its own cluster. Group Average and "
              "Ward absorb the outliers and recover the two clusters already "
              "at K = 2."),
    ),
    "shape": dict(
        title="Shape — elongated and non-globular clusters",
        short="3 · Shape",
        tile_desc="elongated / moons",
        method="single",
        k=2,
        n_true=2,
        note=("What to look for: MIN walks along each long cluster and keeps "
              "both shapes whole. MAX, Group Average and Ward prefer compact, "
              "round groups, so they cut straight across the two strands. "
              "Switch to Two moons to see the same effect on curved clusters."),
        note_moons=("What to look for: MIN follows the curved nearest-neighbour "
                    "path and recovers each moon. MAX, Group Average and Ward "
                    "cut straight across because they favour compact clusters."),
    ),
    "spread": dict(
        title="Spread and size — a wide cluster next to a tight one",
        short="4 · Spread & size",
        tile_desc="unequal size / spread",
        method="complete",
        k=2,
        n_true=2,
        note=("What to look for: MAX breaks the wide cluster and attaches part "
              "of it to the tight one — it favours clusters of similar "
              "diameter. Ward pushes towards equal-variance clusters and also "
              "splits the wide one. Group Average lands in between and often "
              "keeps both clusters whole."),
    ),
    "inversion": dict(
        title="Centroid inversion — a non-monotone dendrogram",
        short="5 · Inversion",
        tile_desc="Centroid method",
        method="centroid",
        k=2,
        n_true=3,
        note=("What to look for: with Centroid, the last merge happens at a "
              "smaller height than the one before it, so the dendrogram is "
              "non-monotone and there is no clean horizontal cut at K = 2. "
              "The other four methods do not invert."),
    ),
}

# Slide 12 / lecture-demo example: three tight pairs L, R, T. After the
# three pairs form, merging R with T moves that centroid toward L, so
# d(L, R∪T) is smaller than d(R, T).
INVERSION_POINTS = np.array([
    [0.0, 0.0],
    [0.2, 0.0],
    [8.0, 0.0],
    [8.2, 0.0],
    [4.3, 6.0],
    [4.5, 6.0],
], dtype=float)
INVERSION_LABELS = np.array([0, 0, 1, 1, 2, 2], dtype=int)


def preset_note(preset_id: str, variant: str | None = None) -> str:
    if not preset_id or preset_id == "custom" or preset_id not in PRESET_META:
        return ""
    meta = PRESET_META[preset_id]
    if preset_id == "shape" and variant == "moons":
        return meta["note_moons"]
    return meta["note"]


def _disk(rng, center, n, radius):
    theta = rng.uniform(0, 2 * np.pi, n)
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    return np.column_stack([center[0] + r * np.cos(theta),
                            center[1] + r * np.sin(theta)])


def _ellipse(rng, center, n, rx, ry):
    theta = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(rng.uniform(0, 1, n))
    return np.column_stack([center[0] + rx * r * np.cos(theta),
                            center[1] + ry * r * np.sin(theta)])


def _preset_chaining():
    """Two blobs joined by a thin bridge; a modest neck inside the right
    blob is weaker than the bridge, so MIN's K = 2 cut breaks the right
    blob instead of cutting at the original gap."""
    rng = np.random.default_rng(8)
    left = _disk(rng, (-2.55, 0.0), 26, 0.72)
    right = _ellipse(rng, (2.15, 0.0), 40, 1.85, 0.80)
    neck = ((right[:, 0] > 2.20) & (right[:, 0] < 2.62)
            & (np.abs(right[:, 1]) < 0.28))
    right = right[~neck]
    xs = np.linspace(-1.75, 0.25, 9)
    bridge = np.column_stack([xs, rng.normal(0, 0.045, 9)])
    X = np.vstack([left, right, bridge])
    # Ground truth is the left/right split (x = 0.2 sits in the gap), so
    # the on-screen ARI matches what the picture shows.
    y = (X[:, 0] >= 0.2).astype(int)
    core = np.arange(len(X)) < (len(left) + len(right))
    return X, y, core, dict(seed=8, shape="blobs", spread=0.0, outlier_pct=0.0)


def _preset_outliers():
    """Two compact blobs plus two far-away points."""
    rng = np.random.default_rng(0)
    n_each, sep, std, far = 22, 2.8, 0.22, 5.5
    a = rng.normal([-sep, 0.0], std, size=(n_each, 2))
    b = rng.normal([sep, 0.0], std, size=(n_each, 2))
    base = np.array([[0.0, far], [-far * 0.7, far * 0.85]])
    outs = base + rng.normal(0, 0.12, size=base.shape)
    X = np.vstack([a, b, outs])
    y = np.concatenate([np.zeros(n_each, int), np.ones(n_each, int),
                        np.full(len(outs), OUTLIER_LABEL)])
    core = y >= 0
    return X, y, core, dict(seed=0, shape="blobs", spread=std,
                            outlier_pct=round(100.0 * len(outs) / len(X), 1))


def _preset_shape_elongated():
    """Two long, parallel, close strands."""
    rng = np.random.default_rng(0)
    n_each, length, gap, noise = 24, 7.0, 1.15, 0.08
    t = np.linspace(-length / 2, length / 2, n_each)
    a = np.column_stack([np.full(n_each, -gap / 2) + rng.normal(0, noise, n_each),
                         t + rng.normal(0, noise, n_each)])
    b = np.column_stack([np.full(n_each, +gap / 2) + rng.normal(0, noise, n_each),
                         t + rng.normal(0, noise, n_each)])
    X = np.vstack([a, b])
    y = np.concatenate([np.zeros(n_each, int), np.ones(n_each, int)])
    return X, y, np.ones(len(X), bool), dict(seed=0, shape="aniso",
                                             spread=noise, outlier_pct=0.0)


def _preset_shape_moons():
    X, y = make_moons(n_samples=50, noise=0.04, random_state=0)
    X = X * 4.0
    return X, y.astype(int), np.ones(len(X), bool), dict(
        seed=0, shape="moons", spread=0.04, outlier_pct=0.0)


def _preset_spread():
    """A small tight clump sitting just outside a large, wide disk."""
    rng = np.random.default_rng(7)
    n_small, n_large, cx, R, ss = 12, 50, -2.2, 1.5, 0.18
    small = rng.normal([cx, 0.0], ss, size=(n_small, 2))
    theta = rng.uniform(0, 2 * np.pi, n_large)
    r = np.sqrt(rng.uniform(0, 1, n_large)) * R
    large = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    X = np.vstack([small, large])
    y = np.concatenate([np.zeros(n_small, int), np.ones(n_large, int)])
    return X, y, np.ones(len(X), bool), dict(seed=7, shape="blobs",
                                             spread=0.8, outlier_pct=0.0)


def _preset_inversion():
    X = INVERSION_POINTS.copy()
    y = INVERSION_LABELS.copy()
    return X, y, np.ones(len(X), bool), dict(seed=0, shape="blobs",
                                             spread=0.0, outlier_pct=0.0)


_PRESET_BUILDERS = {
    "chaining": _preset_chaining,
    "outliers": _preset_outliers,
    "spread": _preset_spread,
    "inversion": _preset_inversion,
}


def generate_preset(preset_id: str, variant: str | None = None):
    """Return (X, y, meta) for a prepared teaching example.

    y uses OUTLIER_LABEL (-1) for the far points in the outliers preset.
    meta['core'] is a boolean mask of the 'true cluster' points (it drops
    the bridge in chaining and the outliers in the outliers preset) so
    ARI can be scored on the claim the preset is making.
    """
    if preset_id not in PRESET_IDS:
        raise ValueError(f"unknown preset {preset_id}")
    variant = "elongated" if variant not in SHAPE_VARIANTS else variant
    if preset_id == "shape":
        X, y, core, extra = (_preset_shape_moons() if variant == "moons"
                             else _preset_shape_elongated())
    else:
        variant = None
        X, y, core, extra = _PRESET_BUILDERS[preset_id]()
    # Nudge any exact origin so cosine distance stays defined, as in
    # generate_data, without changing the geometry in any visible way.
    X = np.asarray(X, float).copy()
    y = np.asarray(y, int)
    meta = dict(PRESET_META[preset_id])
    meta.update(extra)
    meta["id"] = preset_id
    meta["variant"] = variant
    meta["core"] = np.asarray(core, bool)
    meta["note"] = preset_note(preset_id, variant)
    if preset_id == "shape" and variant == "moons":
        meta["title"] = "Shape — two moons"
    return X, y, meta


# ---------------------------------------------------------------------------
# Linkage
# ---------------------------------------------------------------------------
def compute_linkage(X: np.ndarray, method: str, metric: str) -> np.ndarray:
    """Full merge history Z (n-1, 4) in scipy format.

    single/complete/average: scipy.linkage on pdist(X, metric).
    centroid/ward: scipy.linkage on the raw coordinates (Euclidean only).
    For Ward, scipy's height is sqrt(2·ΔSSE); use display_height() to get
    the slide's ΔSSE.
    """
    X = np.asarray(X, float)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError("need at least 2 points")
    if len(X) > N_MAX:
        raise ValueError(f"n={len(X)} exceeds the cap of {N_MAX}")
    if method not in LINKAGES:
        raise ValueError(f"unknown linkage {method}")
    metric = effective_metric(method, metric)
    if method in EUCLID_ONLY:
        return linkage(X, method=method)
    return linkage(pdist(X, metric=metric), method=method)


def display_heights(Z: np.ndarray, method: str) -> np.ndarray:
    """Merge distances in slide units (Ward: ΔSSE = h²/2)."""
    h = Z[:, 2].astype(float)
    if method == "ward":
        return h ** 2 / 2.0
    return h


def labels_after(Z: np.ndarray, n: int, merges: int) -> np.ndarray:
    """Cluster id (root-node id in Z numbering) of every point after the
    first `merges` merges. Works for non-monotone trees (centroid
    inversions) because it follows merge ORDER, not height."""
    owner = np.arange(n)
    members = {i: [i] for i in range(n)}
    for s in range(int(merges)):
        a, b = int(Z[s, 0]), int(Z[s, 1])
        new = n + s
        members[new] = members.pop(a) + members.pop(b)
        owner[members[new]] = new
    return owner


def cut_k(Z: np.ndarray, n: int, k: int) -> np.ndarray:
    """K clusters = state after n-K merges. Returns labels 0..K-1 ordered
    by cluster size (largest first)."""
    k = int(min(max(k, 1), n))
    owner = labels_after(Z, n, n - k)
    ids, counts = np.unique(owner, return_counts=True)
    order = ids[np.argsort(-counts, kind="stable")]
    remap = {cid: i for i, cid in enumerate(order)}
    return np.array([remap[o] for o in owner])


def color_labels(Z: np.ndarray, n: int, k: int, y: np.ndarray) -> np.ndarray:
    """cut_k labels renumbered so that colours are comparable across
    methods: the cluster that best overlaps true cluster t gets colour t
    (Hungarian matching on the contingency table); clusters with no true
    partner get the next free colours. Only the colour changes, never the
    partition, so ARI is unaffected."""
    from scipy.optimize import linear_sum_assignment
    lab = cut_k(Z, n, k)
    y = np.asarray(y)
    true_ids = np.unique(y[y >= 0])
    if len(true_ids) == 0:
        return lab
    C = np.array([[np.sum((lab == c) & (y == t)) for t in true_ids]
                  for c in range(k)])
    rows, cols = linear_sum_assignment(-C)
    new = {}
    for r, c in zip(rows, cols):
        if C[r, c] > 0:
            new[r] = int(true_ids[c])
    nxt = int(true_ids.max()) + 1
    for c in range(k):                    # unmatched: by size (cut_k order)
        if c not in new:
            new[c] = nxt
            nxt += 1
    return np.array([new[c] for c in lab])


def cut_height(Z: np.ndarray, method: str, n: int, k: int):
    """Height for the horizontal cut line giving K clusters, or None."""
    h = display_heights(Z, method)
    k = int(min(max(k, 1), n))
    if k >= n:
        return float(h.min()) / 2
    if k == 1:
        return float(h.max()) * 1.03
    last_done = h[n - k - 1]       # last merge we keep
    next_merge = h[n - k]          # first merge we undo
    if next_merge < last_done:     # inversion – no clean horizontal cut
        return None
    return float((last_done + next_merge) / 2)


def has_inversion(Z: np.ndarray) -> bool:
    return bool(np.any(np.diff(Z[:, 2]) < -1e-12))


def ari(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Adjusted Rand Index; outliers (-1) count as one more true label."""
    return float(adjusted_rand_score(y_true, y_pred))


# ---------------------------------------------------------------------------
# Silhouette coefficient (Tan, Steinbach & Kumar)
# ---------------------------------------------------------------------------
def silhouette_defined(labels) -> bool:
    """True iff 2 <= number of clusters <= n-1 (sklearn's requirement).

    K = 1 has no neighbour cluster, so bᵢ is undefined.  K = n means every
    point is a singleton, so aᵢ is undefined.  Both cases are reported as
    undefined in the GUI, rather than raising.
    """
    labels = np.asarray(labels)
    n = len(labels)
    if n < 3:
        return False
    k = len(np.unique(labels))
    return 2 <= k <= n - 1


def silhouette_parts(X: np.ndarray, labels, metric: str = "euclidean"):
    """Return (s, a, b) per point, or None if the silhouette is undefined.

    Textbook definition (Tan, Steinbach & Kumar):
        aᵢ = mean distance from i to the other points in its own cluster
        bᵢ = min over other clusters C of (mean distance from i to points in C)
        sᵢ = (bᵢ − aᵢ) / max(aᵢ, bᵢ)
    A singleton has sᵢ = 0, as in sklearn (aᵢ is then nan; bᵢ is still
    the nearest-cluster mean).  Distances use `metric`.
    """
    X = np.asarray(X, float)
    labels = np.asarray(labels)
    if not silhouette_defined(labels):
        return None
    n = len(labels)
    D = pairwise_matrix(X, metric)
    clusters = np.unique(labels)
    members = {c: np.flatnonzero(labels == c) for c in clusters}
    s = np.zeros(n)
    a_arr = np.full(n, np.nan)
    b_arr = np.full(n, np.nan)
    for i in range(n):
        own = members[labels[i]]
        b = min(float(D[i, members[c]].mean())
                for c in clusters if c != labels[i])
        b_arr[i] = b
        if len(own) == 1:
            s[i] = 0.0
            continue
        a = float(D[i, own[own != i]].mean())
        a_arr[i] = a
        denom = max(a, b)
        s[i] = 0.0 if denom == 0.0 else (b - a) / denom
    return s, a_arr, b_arr


def silhouette_samples(X: np.ndarray, labels, metric: str = "euclidean"):
    """Per-point silhouette sᵢ, or None if it is undefined."""
    parts = silhouette_parts(X, labels, metric)
    return None if parts is None else parts[0]


def silhouette_score(X: np.ndarray, labels, metric: str = "euclidean"):
    """Mean silhouette s, or None if it is undefined."""
    s = silhouette_samples(X, labels, metric)
    return None if s is None else float(np.mean(s))


def silhouette_cluster_means(labels, samples):
    """[(cluster_id, mean sᵢ, size), ...] in first-seen cluster order."""
    labels = np.asarray(labels)
    samples = np.asarray(samples, float)
    out = []
    for c in np.unique(labels):
        mask = labels == c
        out.append((c, float(samples[mask].mean()), int(mask.sum())))
    return out


# ---------------------------------------------------------------------------
# Animation helpers
# ---------------------------------------------------------------------------
def stable_colors(Z: np.ndarray, n: int, merges: int):
    """Colour index per point after `merges` merges. Singletons -> -1.
    A new cluster inherits the colour of its larger coloured child, so
    colours do not jump around while the animation plays."""
    color_of = {}
    members = {i: [i] for i in range(n)}
    next_color = 0
    for s in range(int(merges)):
        a, b = int(Z[s, 0]), int(Z[s, 1])
        new = n + s
        ca, cb = color_of.pop(a, None), color_of.pop(b, None)
        ma, mb = members.pop(a), members.pop(b)
        if ca is not None and cb is not None:
            c = ca if len(ma) >= len(mb) else cb
        elif ca is not None:
            c = ca
        elif cb is not None:
            c = cb
        else:
            c = next_color
            next_color += 1
        color_of[new] = c
        members[new] = ma + mb
    out = np.full(n, -1)
    for cid, pts in members.items():
        if cid in color_of:
            out[pts] = color_of[cid]
    return out


def merge_parts(Z: np.ndarray, n: int, step: int):
    """Point indices of the two clusters joined in merge number `step`
    (0-based)."""
    members = {i: [i] for i in range(n)}
    for s in range(int(step) + 1):
        a, b = int(Z[s, 0]), int(Z[s, 1])
        if s == step:
            return members[a], members[b]
        members[n + s] = members.pop(a) + members.pop(b)
    raise IndexError(step)


def witness_segment(X, A, B, method, metric):
    """Two points that illustrate d(A,B): closest pair for MIN, farthest
    pair for MAX, cluster means for the others."""
    A, B = np.asarray(A), np.asarray(B)
    if method in ("single", "complete"):
        from scipy.spatial.distance import cdist
        D = cdist(X[A], X[B], metric=effective_metric(method, metric))
        idx = np.argmin(D) if method == "single" else np.argmax(D)
        i, j = np.unravel_index(idx, D.shape)
        return X[A[i]], X[B[j]]
    return X[A].mean(axis=0), X[B].mean(axis=0)


# ---------------------------------------------------------------------------
# Dendrogram geometry (our own layout so link i == Z row i)
# ---------------------------------------------------------------------------
def dendro_layout(Z: np.ndarray, method: str):
    """Returns (leaf_order, links) where links[i] = (xs, ys) of the
    U-shape for merge i, plus node x / height arrays."""
    n = Z.shape[0] + 1
    order = leaves_list(Z)
    x = np.zeros(2 * n - 1)
    x[order] = np.arange(n)
    h = np.zeros(2 * n - 1)
    hd = display_heights(Z, method)
    links = []
    for s in range(n - 1):
        a, b = int(Z[s, 0]), int(Z[s, 1])
        node = n + s
        x[node] = (x[a] + x[b]) / 2
        h[node] = hd[s]
        links.append(([x[a], x[a], x[b], x[b]], [h[a], h[node], h[node], h[b]]))
    return order, links, x, h


def link_cluster_colors(Z: np.ndarray, n: int, k: int, labels=None):
    """Colour index for each link at a K cut: links inside cluster c get c,
    links above the cut get -1 (drawn dark gray). `labels` = per-point
    colour ids for this cut (default: cut_k)."""
    k = int(min(max(k, 1), n))
    if labels is None:
        labels = cut_k(Z, n, k)
    members = {i: [i] for i in range(n)}
    out = []
    for s in range(n - 1):
        a, b = int(Z[s, 0]), int(Z[s, 1])
        members[n + s] = members.pop(a) + members.pop(b)
        out.append(int(labels[members[n + s][0]]) if s < n - k else -1)
    return out


# ---------------------------------------------------------------------------
# Export (matplotlib, no kaleido)
# ---------------------------------------------------------------------------
def render_export(X, y, results: dict, metric: str, k: int,
                  data_desc: str, computed_for_export=()):
    """results: {method: Z}. Returns (png_bytes, pdf_bytes)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(X)
    fig, axes = plt.subplots(2, 5, figsize=(25, 10.5),
                             gridspec_kw={"height_ratios": [1.25, 1]})
    for col, method in enumerate(LINKAGES):
        ax, axd = axes[0, col], axes[1, col]
        Z = results.get(method)
        em = effective_metric(method, metric)
        if Z is None:
            for a in (ax, axd):
                a.text(0.5, 0.5, "not run", ha="center", va="center",
                       fontsize=20, color="#666", transform=a.transAxes)
                a.set_xticks([]); a.set_yticks([])
            ax.set_title(f"{LINKAGE_LABEL[method]}\n{METRIC_LABEL[em]}",
                         fontsize=15)
            continue
        lab = color_labels(Z, n, k, y)
        score = ari(y, lab)
        for c in np.unique(lab):
            m = lab == c
            ax.scatter(X[m, 0], X[m, 1], s=42, c=PALETTE[c % len(PALETTE)],
                       edgecolor="white", linewidth=0.6)
        out = y == OUTLIER_LABEL
        if out.any():
            ax.scatter(X[out, 0], X[out, 1], s=110, facecolor="none",
                       edgecolor="black", linewidth=1.2, label="true outlier")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{LINKAGE_LABEL[method]}\n{METRIC_LABEL[em]} · K={k} · "
                     f"ARI={score:.2f}", fontsize=16)
        # dendrogram
        _, links, _, _ = dendro_layout(Z, method)
        lc = link_cluster_colors(Z, n, k, lab)
        for (xs, ys), c in zip(links, lc):
            axd.plot(xs, ys, color="#444" if c < 0 else PALETTE[c % len(PALETTE)],
                     lw=1.1)
        ch = cut_height(Z, method, n, k)
        if ch is not None:
            axd.axhline(ch, color="#D55E00", ls="--", lw=1.8)
        axd.set_xticks([])
        axd.set_xlim(-1, n)
        axd.set_ylabel("ΔSSE" if method == "ward" else "merge distance",
                       fontsize=12)
        if has_inversion(Z):
            axd.set_title("inversion: heights not monotone", fontsize=11,
                          color="#D55E00")
        for sp in ("top", "right"):
            axd.spines[sp].set_visible(False)
    fig.suptitle("094700 · Lecture 3 · Hierarchical clustering — "
                 f"{data_desc}  ·  K = {k}", fontsize=20, y=0.995)
    fig.text(0.5, 0.005, "Circled points = true outliers (own label in ARI). "
             "Dashed line = cut giving K clusters. Ward heights shown as ΔSSE "
             "(slide 6).", ha="center", fontsize=12, color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    png, pdf = io.BytesIO(), io.BytesIO()
    fig.savefig(png, format="png", dpi=110)
    fig.savefig(pdf, format="pdf")
    plt.close(fig)
    return png.getvalue(), pdf.getvalue()


# ---------------------------------------------------------------------------
# Point-to-point distance and the similarity matrix (slide 5)
# ---------------------------------------------------------------------------
# Slide 5 calls the n x n table of pairwise values the "similarity matrix"
# and notes it "contains similarities/distances (here: distances)". The
# slides give no similarity formula, so for the "Similarities" view we use
# the standard transforms below and print them on screen.
DISTANCE_FORMULA = {
    "euclidean": "D[i, j] = ‖xi − xj‖ = √((xi1 − xj1)² + (xi2 − xj2)²)",
    "cityblock": "D[i, j] = |xi1 − xj1| + |xi2 − xj2|",
    "cosine": "D[i, j] = 1 − xi·xj / (‖xi‖·‖xj‖)",
}
SIMILARITY_FORMULA = {
    "euclidean": "S[i, j] = 1 / (1 + D[i, j])   (1 = same point, → 0 far apart)",
    "cityblock": "S[i, j] = 1 / (1 + D[i, j])   (1 = same point, → 0 far apart)",
    "cosine": "S[i, j] = cos θ = xi·xj / (‖xi‖·‖xj‖) = 1 − D[i, j]   (−1 … 1)",
}


def pairwise_matrix(X: np.ndarray, metric: str) -> np.ndarray:
    """n x n distance (proximity) matrix with the chosen point metric."""
    return squareform(pdist(np.asarray(X, float), metric=metric))


def similarity_from_distance(D: np.ndarray, metric: str) -> np.ndarray:
    """Cosine similarity for the cosine metric, 1/(1+d) otherwise."""
    D = np.asarray(D, float)
    return 1.0 - D if metric == "cosine" else 1.0 / (1.0 + D)


def point_distance(X: np.ndarray, i: int, j: int, metric: str) -> float:
    """Distance between points i and j with the chosen point metric."""
    return float(pdist(np.asarray(X, float)[[int(i), int(j)]], metric=metric)[0])


def _num(v: float, nd: int = 2) -> str:
    """Number with a real minus sign (−), which reads better on a projector."""
    return f"{v:.{nd}f}".replace("-", "−")


def distance_steps(X: np.ndarray, i: int, j: int, metric: str) -> str:
    """The slide-style worked computation of d(A, B) on one line."""
    a, b = np.asarray(X[int(i)], float), np.asarray(X[int(j)], float)
    dx, dy = a[0] - b[0], a[1] - b[1]
    d = point_distance(X, i, j, metric)
    if metric == "euclidean":
        return (f"d(A, B) = √(({_num(dx)})² + ({_num(dy)})²) = "
                f"√{dx * dx + dy * dy:.3f} = {d:.3f}")
    if metric == "cityblock":
        return (f"d(A, B) = |{_num(dx)}| + |{_num(dy)}| = "
                f"{abs(dx):.2f} + {abs(dy):.2f} = {d:.3f}")
    cos = 1.0 - d
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    par = lambda v, nd=2: f"({_num(v, nd)})" if v < 0 else _num(v, nd)
    return (f"d(A, B) = 1 − A·B / (‖A‖ ‖B‖) = 1 − {par(a @ b)} / "
            f"({np.linalg.norm(a):.2f} × {np.linalg.norm(b):.2f}) = "
            f"1 − {par(cos, 3)} = {d:.3f}   (angle {ang:.0f}°)")


def leaf_order(Z: np.ndarray) -> np.ndarray:
    """Point indices in dendrogram (left-to-right leaf) order."""
    return leaves_list(Z)


def contiguous_blocks(labels_in_order) -> list:
    """[(start, end), ...] runs of equal labels, e.g. cluster blocks along
    the diagonal of a matrix ordered by dendrogram leaves."""
    out, start = [], 0
    for t in range(1, len(labels_in_order) + 1):
        if t == len(labels_in_order) or labels_in_order[t] != labels_in_order[start]:
            out.append((start, t - 1))
            start = t
    return out
