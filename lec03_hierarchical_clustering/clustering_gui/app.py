#!/usr/bin/env python3
"""
094700 · Lecture 3 · Hierarchical (agglomerative) clustering — live demo

    make run          # then open http://127.0.0.1:8050
    python app.py [--port 8050] [--host 127.0.0.1] [--open]

State lives in the browser (dcc.Store): the dataset, a cache of linkage
results keyed by (linkage, metric), the animation step, the two points A/B
being measured, manual anchors, and which metric the similarity matrix was
computed for. Nothing per-user is kept in a server-global variable, so many
people can use one server at once without seeing each other's data.
Regenerating data clears the cache, the A/B pair and the matrix.

On a public host, set PUBLIC_MODE=1 so Export only offers a browser
download and does not write under exports/ (which would fill the disk and
could leak files between visitors). Classroom `make run` still writes both.
gunicorn serves the Flask `server` object:  gunicorn app:server ...
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

import hc_core as hc

HERE = Path(__file__).resolve().parent
EXPORT_DIR = HERE / "exports"
DEFAULTS = hc.DataParams()          # n=60, k=3, spread=0.8, blobs, 5%, seed 42


def _env_flag(name, default=False):
    v = os.environ.get(name, "")
    if str(v).strip() == "":
        return default
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


# Read at import so `PUBLIC_MODE = False` in tests can override it.
PUBLIC_MODE = _env_flag("PUBLIC_MODE", False)


def write_exports_to_disk():
    """Classroom `make run` writes PNG/PDF under exports/. On a public
    server (PUBLIC_MODE=1) the browser download is the only copy, so one
    visitor cannot fill the disk or see another's file. Set WRITE_EXPORTS=1
    to force disk writes, or 0 to disable them."""
    if str(os.environ.get("WRITE_EXPORTS", "")).strip() != "":
        return _env_flag("WRITE_EXPORTS", False)
    return not PUBLIC_MODE
FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=18,
            color="#111")
SPEEDS = {1: 0.5, 2: 1, 3: 2, 4: 4, 5: 8, 6: 16}   # slider value -> merges/s


# ---------------------------------------------------------------------------
# Store helpers
# ---------------------------------------------------------------------------
def make_dataset(params: hc.DataParams) -> dict:
    params = hc.clamp_params(params)
    X, y = hc.generate_data(params)
    desc = (f"{hc.SHAPE_LABEL[params.shape]} · n={params.n} · "
            f"{hc.true_cluster_count(params)} true clusters · spread "
            f"{params.spread:g} · {params.outlier_pct:g}% outliers · "
            f"seed {params.seed}"
            + (" · manual centres" if params.centers is not None else ""))
    return {"X": X.tolist(), "y": y.tolist(), "desc": desc,
            "params": params.__dict__.copy(),
            "stamp": dt.datetime.now().isoformat()}


def make_preset_dataset(preset_id: str, variant: str | None = None) -> dict:
    """Pack a prepared teaching example into the same Store shape as
    make_dataset. The points are fixed (not re-drawn from the sliders)."""
    X, y, meta = hc.generate_preset(preset_id, variant)
    n_true = int(meta["n_true"])
    extra = ""
    if preset_id == "shape" and meta.get("variant") == "moons":
        extra = " · two moons"
    elif preset_id == "shape":
        extra = " · elongated"
    desc = (f"Preset · {meta['title']}{extra} · n={len(X)} · "
            f"{n_true} true clusters")
    params = dict(n=int(len(X)), k=n_true, spread=float(meta["spread"]),
                  shape=meta["shape"], outlier_pct=float(meta["outlier_pct"]),
                  seed=int(meta["seed"]), centers=None)
    return {"X": X.tolist(), "y": y.tolist(), "desc": desc,
            "params": params, "preset": meta["id"],
            "variant": meta.get("variant"),
            "stamp": dt.datetime.now().isoformat()}


def unpack(data):
    return np.asarray(data["X"], float), np.asarray(data["y"], int)


def safe_data(data):
    """Sanitized (X, y) from a Store payload, or None if it is missing
    or looks tampered with (wrong shape, too many points, non-finite)."""
    try:
        X = np.asarray(data["X"], float)
        y = np.asarray(data["y"], int)
    except (TypeError, ValueError, KeyError):
        return None
    if X.ndim != 2 or X.shape[1] != 2 or y.ndim != 1 or len(y) != len(X):
        return None
    n = len(X)
    if n < 2 or n > hc.N_MAX or not np.isfinite(X).all():
        return None
    return X, y


def sanitize_method(method):
    return method if method in hc.LINKAGES else "single"


def sanitize_metric(metric):
    return metric if metric in hc.METRICS else "euclidean"


def get_Z(cache, method, metric, n=None):
    z = (cache or {}).get(hc.cache_key(method, metric))
    if z is None:
        return None
    try:
        arr = np.asarray(z, float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] < 1 or arr.shape[0] >= hc.N_MAX:
        return None
    if n is not None and arr.shape[0] != n - 1:
        return None
    if not np.isfinite(arr).all():
        return None
    return arr


def run_into_cache(cache, X, method, metric):
    cache = dict(cache or {})
    X = np.asarray(X, float)
    if len(X) < 2 or len(X) > hc.N_MAX:
        return cache
    method, metric = sanitize_method(method), sanitize_metric(metric)
    cache[hc.cache_key(method, metric)] = hc.compute_linkage(X, method, metric).tolist()
    return cache


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def base_layout(fig, title, uirev="keep"):
    """Shared projector-friendly styling. `uirev` controls when Plotly
    forgets a user's zoom: keep it while the same thing is shown."""
    fig.update_layout(
        template="plotly_white", font=FONT, title=dict(text=title, x=0.01,
                                                     font=dict(size=22)),
        margin=dict(l=60, r=20, t=60, b=50), showlegend=False,
        uirevision=uirev, plot_bgcolor="white", paper_bgcolor="white",
    )
    return fig


def truth_symbols(y):
    syms = []
    for v in y:
        syms.append("x-thin-open" if v == hc.OUTLIER_LABEL
                    else hc.TRUE_SYMBOLS[v % len(hc.TRUE_SYMBOLS)])
    return syms


def add_measurement(fig, X, measure):
    """Two-point distance overlay: labelled points A and B, the path that
    the metric measures (straight line / L-shaped city-block path / two
    rays from the origin for cosine), and the value at the midpoint."""
    a, b, metric = measure.get("a"), measure.get("b"), measure["metric"]
    ink = dict(color="#000000", width=4)
    pts = [(lab, i) for lab, i in (("A", a), ("B", b)) if i is not None]
    if a is not None and b is not None:
        pa, pb = X[a], X[b]
        if metric == "euclidean":
            fig.add_trace(go.Scatter(x=[pa[0], pb[0]], y=[pa[1], pb[1]],
                                     mode="lines", hoverinfo="skip", line=ink))
        elif metric == "cityblock":
            # |x1 - y1| + |x2 - y2|: walk along the axes, like city blocks
            fig.add_trace(go.Scatter(x=[pa[0], pb[0], pb[0]], y=[pa[1], pa[1], pb[1]],
                                     mode="lines", hoverinfo="skip", line=ink))
            fig.add_trace(go.Scatter(x=[pa[0], pb[0]], y=[pa[1], pb[1]], mode="lines",
                                     hoverinfo="skip",
                                     line=dict(color="#777", width=2, dash="dot")))
        else:
            # cosine distance depends only on the angle at the origin
            fig.add_trace(go.Scatter(
                x=[pa[0], 0, pb[0]], y=[pa[1], 0, pb[1]], mode="lines+markers+text",
                hoverinfo="skip", line=dict(color="#000", width=3, dash="dash"),
                marker=dict(size=[0, 14, 0], color="#000", symbol="cross"),
                text=["", "origin", ""], textposition="bottom center",
                textfont=dict(size=18, color="#000")))
        mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
        fig.add_annotation(
            x=mx, y=my, showarrow=False, yshift=22,
            text=f"<b>d(A, B) = {measure['d']:.3f}</b>  ({hc.METRIC_LABEL[metric]})",
            font=dict(size=22, color="#000"), bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#000", borderwidth=2, borderpad=4)
    if pts:
        idx = [i for _, i in pts]
        fig.add_trace(go.Scatter(
            x=X[idx, 0], y=X[idx, 1], mode="markers+text", hoverinfo="skip",
            customdata=idx,
            text=[f"<b>{lab}</b> #{i}" for lab, i in pts], textposition="top center",
            textfont=dict(size=22, color="#000"),
            marker=dict(size=30, color="rgba(0,0,0,0)",
                        line=dict(color="#000", width=4))))


def scatter_figure(X, y, color_idx, show_truth, title, highlight=None,
                   witness=None, witness_label=None, uirev="keep", measure=None):
    """color_idx: per-point palette index, -1 = unclustered singleton.
    measure: None, or {"a", "b", "metric", "d"} for the two-point overlay
    (when measuring, the orange merge 'witness' segment is hidden so the
    two lines are never confused; the black merge rings stay)."""
    fig = go.Figure()
    n = len(X)
    colors = [hc.SINGLETON_GRAY if c < 0 else hc.PALETTE[c % len(hc.PALETTE)]
              for c in color_idx]
    sizes = np.where(np.asarray(color_idx) < 0, 11, 15).astype(float)
    if n > 150:
        sizes *= 0.75
    symbols = truth_symbols(y) if show_truth else ["circle"] * n
    line_w = [1.0] * n
    line_c = ["white"] * n
    if show_truth:
        line_c = ["#222"] * n
        line_w = [0.8] * n
        for i, v in enumerate(y):
            if v == hc.OUTLIER_LABEL:   # open symbol: colour the line instead
                line_c[i] = colors[i] if color_idx[i] >= 0 else "#555"
                line_w[i] = 2.5
                sizes[i] = 16
    hover = [f"point {i}<br>true label: "
             f"{'outlier' if y[i] == hc.OUTLIER_LABEL else y[i]}" for i in range(n)]
    fig.add_trace(go.Scatter(
        x=X[:, 0], y=X[:, 1], mode="markers", hovertext=hover, hoverinfo="text",
        customdata=np.arange(n),          # point index, read back on click
        marker=dict(color=colors, size=sizes, symbol=symbols,
                    line=dict(color=line_c, width=line_w))))
    if highlight is not None:
        A, B = highlight
        for part in (A, B):
            fig.add_trace(go.Scatter(
                x=X[part, 0], y=X[part, 1], mode="markers", hoverinfo="skip",
                marker=dict(size=22, color="rgba(0,0,0,0)",
                            line=dict(color=hc.HIGHLIGHT, width=3))))
    if witness is not None and measure is None:
        (p, q) = witness
        fig.add_trace(go.Scatter(
            x=[p[0], q[0]], y=[p[1], q[1]], mode="lines+markers",
            hoverinfo="skip",
            line=dict(color="#D55E00", width=4, dash="dash"),
            marker=dict(size=9, color="#D55E00", symbol="x")))
        if witness_label:
            fig.add_annotation(x=(p[0] + q[0]) / 2, y=(p[1] + q[1]) / 2,
                               text=witness_label, showarrow=False,
                               font=dict(size=20, color="#D55E00"),
                               bgcolor="rgba(255,255,255,0.85)", yshift=18)
    if measure is not None:
        add_measurement(fig, X, measure)
    base_layout(fig, title, uirev)
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False,
                     scaleanchor="x", scaleratio=1)
    return fig


def dendro_figure(Z, method, n, mode, step, k, leaf_colors):
    order, links, _, h = hc.dendro_layout(Z, method)
    hmax = float(max(h.max(), 1e-9))
    fig = go.Figure()
    if mode == "final":
        lc = hc.link_cluster_colors(Z, n, k, leaf_colors)
        groups = {}
        for (xs, ys), c in zip(links, lc):
            groups.setdefault(c, ([], []))
            groups[c][0].extend(xs + [None]); groups[c][1].extend(ys + [None])
        for c, (xs, ys) in groups.items():
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", hoverinfo="skip",
                line=dict(color="#333" if c < 0 else hc.PALETTE[c % len(hc.PALETTE)],
                          width=2.2)))
        ch = hc.cut_height(Z, method, n, k)
        if ch is not None:
            fig.add_hline(y=ch, line=dict(color="#D55E00", width=3, dash="dash"),
                          annotation_text=f"cut → K = {k}",
                          annotation_font=dict(size=18, color="#D55E00"),
                          annotation_position="top right")
        title = f"Dendrogram · {hc.LINKAGE_SHORT[method]}"
    else:
        xs, ys = [], []
        for s in range(max(step - 1, 0)):
            xs.extend(links[s][0] + [None]); ys.extend(links[s][1] + [None])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip",
                                 line=dict(color="#555", width=2)))
        if step >= 1:
            cx, cy = links[step - 1]
            fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", hoverinfo="skip",
                                     line=dict(color="#D55E00", width=5)))
            fig.add_hline(y=cy[1], line=dict(color="#D55E00", width=1.5,
                                             dash="dot"))
        title = f"Dendrogram growing · {hc.LINKAGE_SHORT[method]}"
    # leaves coloured like the scatter
    lcol = [hc.SINGLETON_GRAY if leaf_colors[i] < 0
            else hc.PALETTE[leaf_colors[i] % len(hc.PALETTE)] for i in order]
    fig.add_trace(go.Scatter(x=np.arange(n), y=np.zeros(n), mode="markers",
                             hoverinfo="skip",
                             marker=dict(color=lcol, size=9 if n <= 120 else 6,
                                         line=dict(width=0))))
    # new uirevision each step/method -> our axis ranges always apply
    base_layout(fig, title, f"{method}|{mode}|{step}|{k}|{n}")
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False,
                     range=[-1.5, n + 0.5])
    ylab = "ΔSSE (Ward)" if method == "ward" else "merge distance d(Ci, Cj)"
    if mode != "final":
        # While the tree grows, zoom the height axis to the merges done so
        # far; otherwise early merges are invisible next to the last ones
        # (very visible for Ward, whose ΔSSE grows quadratically).
        hmax = float(max(h[n:n + max(step, 1)].max() * 1.25, 1e-9))
        fig.layout.title.text = (fig.layout.title.text or "") + "  · axis zooms"
    fig.update_yaxes(title=ylab, range=[-0.03 * hmax, 1.06 * hmax],
                     showgrid=True, gridcolor="#eee", zeroline=False)
    return fig


def placeholder_figure(text, title=""):
    fig = go.Figure()
    fig.add_annotation(text=text, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=24, color="#555"))
    base_layout(fig, title)
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    return fig


def silhouette_caption(X, labels, metric, kind="K", k=None) -> str:
    """Projector-friendly one-line score, or a short 'undefined' message."""
    labels = np.asarray(labels)
    n_cl = len(np.unique(labels))
    score = hc.silhouette_score(X, labels, metric)
    if score is None:
        if kind == "K":
            tag = "K = 1" if n_cl <= 1 else "K = n"
            return f"silhouette: undefined ({tag})"
        tag = "1 cluster" if n_cl <= 1 else "every point is its own cluster"
        return f"silhouette: undefined ({tag})"
    if kind == "K":
        return f"silhouette (K = {int(k)}) = {score:.3f}"
    return f"silhouette ({n_cl} clusters) = {score:.3f}"


# Colours for the two mean lines on the silhouette plot (slide: red =
# one cluster, blue = all points).  Vermillion is the Okabe–Ito red.
CLUSTER_COEFF_COLOR = "#D55E00"
CLUSTERING_COEFF_COLOR = "#0072B2"
SIL_HOVER_NAME = "sil-hover"


def _fmt_ab(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "— (singleton)"
    return f"{float(v):.3f}"


def silhouette_figure(X, labels, color_idx, metric, title):
    """Rousseeuw-style silhouette plot, coloured like the scatter plot.

    One horizontal bar per point, grouped by cluster and sorted by sᵢ
    (largest at the top of each group).  A red dashed line in each group
    is that cluster's mean s (cluster coefficient); a blue dashed line is
    the mean over all points (clustering coefficient).  Hover a bar to
    see aᵢ, bᵢ and s.  Undefined cuts show a short message instead.
    """
    labels = np.asarray(labels)
    color_idx = np.asarray(color_idx)
    parts = hc.silhouette_parts(X, labels, metric)
    if parts is None:
        n_cl = len(np.unique(labels)) if len(labels) else 0
        if n_cl <= 1:
            msg = "undefined when K = 1<br>no neighbouring cluster, so bᵢ is missing"
        else:
            msg = "undefined when K = n<br>every point is a singleton, so aᵢ is missing"
        return placeholder_figure(msg, "Silhouette")
    samples, a_arr, b_arr = parts
    # Cluster order: first by displayed colour, then by label, so the bars
    # line up with the colours on the scatter plot.
    clusters = []
    seen = set()
    for c, col in sorted(zip(labels, color_idx), key=lambda t: (t[1] < 0, t[1], t[0])):
        if c not in seen:
            clusters.append(c)
            seen.add(c)
    ys, widths, colors, hovers, ids = [], [], [], [], []
    tick_y, tick_t, cluster_means, cluster_spans = [], [], [], []
    y = 0
    gap = 1.5
    for c in clusters:
        idx = np.flatnonzero(labels == c)
        idx = idx[np.argsort(-samples[idx], kind="stable")]
        start = y
        col = color_idx[idx[0]]
        hexcol = hc.SINGLETON_GRAY if col < 0 else hc.PALETTE[int(col) % len(hc.PALETTE)]
        mean_c = float(samples[idx].mean())
        disp = len(tick_t) + 1
        for i in idx:
            ys.append(y)
            widths.append(float(samples[i]))
            colors.append(hexcol)
            ids.append(int(i))
            hovers.append(
                f"point {int(i)}<br>"
                f"cluster {disp}<br>"
                f"a(i) = {_fmt_ab(a_arr[i])}<br>"
                f"b(i) = {_fmt_ab(b_arr[i])}<br>"
                f"s = {hc._num(float(samples[i]), 3)}"
            )
            y += 1
        tick_y.append((start + y - 1) / 2)
        tick_t.append(f"cluster {disp}   (n = {len(idx)})")
        cluster_means.append(mean_c)
        cluster_spans.append((start - 0.4, y - 0.6))
        y += gap
    mean_s = float(np.mean(samples))
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=widths, y=ys, orientation="h", width=0.9,
        marker=dict(color=colors, line=dict(width=0)),
        customdata=ids,               # point index, used to highlight the scatter
        hovertext=hovers, hoverinfo="text", showlegend=False))
    # Red dashed mean line, one per cluster (cluster coefficient).
    for mean_c, (y0, y1), disp in zip(cluster_means, cluster_spans, range(1, len(clusters) + 1)):
        fig.add_shape(type="line", x0=mean_c, x1=mean_c, y0=y0, y1=y1,
                      line=dict(color=CLUSTER_COEFF_COLOR, width=3, dash="dash"),
                      layer="above")
        left = mean_c <= 0.75
        fig.add_annotation(
            x=mean_c, y=(y0 + y1) / 2, text=f"{mean_c:.2f}",
            showarrow=False, font=dict(size=16, color=CLUSTER_COEFF_COLOR),
            bgcolor="rgba(255,255,255,0.9)",
            xanchor="left" if left else "right", xshift=8 if left else -8)
    # Blue dashed line: mean over all points (clustering coefficient).
    fig.add_vline(x=mean_s, line=dict(color=CLUSTERING_COEFF_COLOR, width=3,
                                      dash="dash"))
    fig.add_annotation(
        x=mean_s, y=1.0, xref="x", yref="paper",
        text=f"all points {mean_s:.2f}", showarrow=False,
        font=dict(size=18, color=CLUSTERING_COEFF_COLOR),
        bgcolor="rgba(255,255,255,0.9)",
        xanchor="left" if mean_s <= 0.7 else "right",
        xshift=8 if mean_s <= 0.7 else -8, yanchor="bottom")
    # Legend entries (dummy traces).
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines",
        line=dict(color=CLUSTER_COEFF_COLOR, width=3, dash="dash"),
        name="cluster coefficient (one cluster)"))
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines",
        line=dict(color=CLUSTERING_COEFF_COLOR, width=3, dash="dash"),
        name="clustering coefficient (all points)"))
    base_layout(fig, title)
    xmin = min(-0.70, min(widths) - 0.08)
    fig.update_xaxes(range=[xmin, 1.05], title_text="s of each point",
                     dtick=0.25, gridcolor="#ddd", zeroline=True,
                     zerolinecolor="#111", zerolinewidth=1.5, title_font=dict(size=16))
    fig.update_yaxes(tickmode="array", tickvals=tick_y, ticktext=tick_t,
                     range=[-0.8, y - gap + 0.4], showgrid=False,
                     zeroline=False, automargin=True, tickfont=dict(size=16))
    # The two mean-line traces keep their names for the tests and for
    # a screen reader; the visible key is the HTML legend in sil-bar,
    # because a Plotly legend does not fit this narrow projector panel.
    fig.update_layout(margin=dict(l=150, r=16, t=52, b=48), bargap=0,
                      showlegend=False)
    return fig


def apply_sil_hover(fig, hover):
    """Ring the scatter-plot point whose silhouette bar is hovered.

    `hover` is Dash/Plotly hoverData (or None on unhover).  Previous
    rings from this helper are removed first, so calling it again is safe.
    """
    if fig is None:
        return fig
    out = go.Figure(fig)
    keep = [t for t in out.data if getattr(t, "name", None) != SIL_HOVER_NAME]
    out.data = tuple(keep)
    if not hover or not hover.get("points"):
        return out
    raw = hover["points"][0].get("customdata")
    if isinstance(raw, (list, tuple, np.ndarray)):
        raw = raw[0] if len(raw) else None
    if raw is None:
        return out
    try:
        idx = int(raw)
    except (TypeError, ValueError):
        return out
    # Coordinates live on the main scatter trace (customdata = point index).
    x = y = None
    for t in out.data:
        cd = t.customdata
        if cd is None or t.x is None or t.y is None:
            continue
        cd = np.asarray(cd).reshape(-1)
        hit = np.flatnonzero(cd == idx)
        if len(hit):
            x, y = float(np.asarray(t.x)[hit[0]]), float(np.asarray(t.y)[hit[0]])
            break
    if x is None:
        return out
    out.add_trace(go.Scatter(
        x=[x], y=[y], mode="markers", hoverinfo="skip",
        name=SIL_HOVER_NAME, showlegend=False,
        marker=dict(size=26, color="rgba(0,0,0,0)",
                    line=dict(color=hc.HIGHLIGHT, width=4))))
    return out


def build_view(data, cache, method, metric, mode, step, k, show_truth,
               measure=None):
    """Pure function used by the render callback (and by the tests)."""
    got = safe_data(data)
    if got is None:
        sc = placeholder_figure("Generate data to begin", "Data")
        dd = placeholder_figure("Generate data to begin", "Dendrogram")
        return sc, dd, "Generate data to begin.", "ARI: –", "silhouette: –", placeholder_figure("Generate data to begin", "Silhouette")
    X, y = got
    n = len(X)
    k = int(min(max(int(k or 1), 1), n))
    method, metric = sanitize_method(method), sanitize_metric(metric)
    em = hc.effective_metric(method, metric)
    Z = get_Z(cache, method, metric, n)
    name = f"{hc.LINKAGE_LABEL[method]} · {hc.METRIC_LABEL[em]}"
    if Z is None:
        col = [-1] * n
        if show_truth:
            col = [(v if v >= 0 else -1) for v in y]
        sc = scatter_figure(X, y, col, show_truth, "Data (not clustered yet)",
                           uirev=data["stamp"], measure=measure)
        dd = placeholder_figure(f"{name}<br>not run yet: press  ▶ Run",
                                "Dendrogram")
        return sc, dd, f"{name}: not run yet. Press Run.", "ARI: –", "silhouette: –", placeholder_figure(f"{name}<br>not run yet: press  ▶ Run", "Silhouette")
    if mode == "final":
        lab = hc.color_labels(Z, n, k, y)   # colours matched to true clusters
        sc = scatter_figure(X, y, lab, show_truth, f"{name} · K = {k}",
                           uirev=data["stamp"], measure=measure)
        leaf_c = lab
        dd = dendro_figure(Z, method, n, "final", n - 1, k, leaf_c)
        score = hc.ari(y, lab)
        status = f"Final result · {n - 1} merges · cut at K = {k}"
        if hc.has_inversion(Z):
            # Second line, kept short so it fits a projector and a ~1024px
            # window. CSS (.status { white-space: pre-line }) honors the
            # newline and wraps if the first line is still tight.
            if hc.cut_height(Z, method, n, k) is None:
                status += ("\nInversion: no clean cut line "
                           "(K taken by merge order)")
            else:
                status += "\nInversion: heights are not monotone"
        sil_txt = silhouette_caption(X, lab, em, kind="K", k=k)
        sil_fig = silhouette_figure(X, lab, lab, em,
                                    f"Silhouette · {name} · K = {k}")
        return sc, dd, status, f"ARI (K = {k}) = {score:.3f}", sil_txt, sil_fig
    # animate
    step = int(min(max(int(step or 0), 0), n - 1))
    colors = hc.stable_colors(Z, n, step)
    hl = wit = wlab = None
    hd = hc.display_heights(Z, method)
    if step >= 1:
        A, B = hc.merge_parts(Z, n, step - 1)
        hl = (A, B)
        wit = hc.witness_segment(X, A, B, method, metric)
        wlab = f"d = {hd[step - 1]:.3g}"
    sc = scatter_figure(X, y, colors, show_truth,
                        f"{name} · {n - step} clusters", hl, wit, wlab,
                        uirev=data["stamp"], measure=measure)
    dd = dendro_figure(Z, method, n, "animate", step, k, colors)
    owner = hc.labels_after(Z, n, step)
    score = hc.ari(y, owner)
    if step == 0:
        status = f"merge 0 / {n - 1} · every point is its own cluster"
    else:
        dname = "ΔSSE" if method == "ward" else "distance"
        status = (f"merge {step} / {n - 1}, {dname} = {hd[step - 1]:.3g}  ·  "
                  f"joined clusters of size {len(A)} + {len(B)}")
    sil_txt = silhouette_caption(X, owner, em, kind="clusters")
    sil_fig = silhouette_figure(X, owner, colors, em,
                                f"Silhouette · {name} · {n - step} clusters")
    return sc, dd, status, f"ARI ({n - step} clusters) = {score:.3f}", sil_txt, sil_fig


def do_export(data, cache, metric, k):
    """Compute any missing linkage for the current metric, render the
    5-panel grid, and optionally save PNG + PDF in exports/. Returns
    (cache, png_bytes, pdf_bytes, base_name, computed_list, wrote).
    In PUBLIC_MODE the disk write is skipped; the browser download is
    always returned to the caller."""
    got = safe_data(data)
    if got is None:
        return dict(cache or {}), None, None, None, [], False
    X, y = got
    n = len(X)
    k = int(min(max(int(k or 1), 1), n))
    metric = sanitize_metric(metric)
    cache = dict(cache or {})
    results, computed = {}, []
    for m in hc.LINKAGES:
        key = hc.cache_key(m, metric)
        z = get_Z(cache, m, metric, n)
        if z is None:
            cache = run_into_cache(cache, X, m, metric)
            computed.append(m)
            z = get_Z(cache, m, metric, n)
        results[m] = z
    png, pdf = hc.render_export(X, y, results, metric, k, data["desc"], computed)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = f"lec3_linkages_{hc.METRIC_LABEL[metric].lower()}_K{k}_{stamp}"
    wrote = False
    if write_exports_to_disk():
        EXPORT_DIR.mkdir(exist_ok=True)
        (EXPORT_DIR / f"{base}.png").write_bytes(png)
        (EXPORT_DIR / f"{base}.pdf").write_bytes(pdf)
        wrote = True
    return cache, png, pdf, base, computed, wrote


# ---------------------------------------------------------------------------
# Two-point distance and similarity matrix helpers
# ---------------------------------------------------------------------------
def valid_index(v, n):
    """An int in 0..n-1, or None (empty / out of range / not a number)."""
    try:
        i = int(v)
    except (TypeError, ValueError):
        return None
    return i if 0 <= i < n and float(v) == i else None


def measure_spec(data, pair, measure_on, metric):
    """Overlay description for scatter_figure, or None when not measuring."""
    if "on" not in (measure_on or []):
        return None
    got = safe_data(data)
    if got is None:
        return None
    n = len(got[0])
    a, b = [valid_index(v, n) for v in (list(pair or []) + [None, None])[:2]]
    if a is None and b is None:
        return None
    spec = {"a": a, "b": b, "metric": metric, "d": None}
    if a is not None and b is not None:
        spec["d"] = hc.point_distance(unpack(data)[0], a, b, metric)
    return spec


def matrix_table(data, spec, values, order, cache, method):
    """The matrix exactly as shown: returns (M, order_idx, metric, Z, how)
    where M is already re-ordered, or None if no matrix was computed for
    the current data."""
    if not spec or spec.get("stamp") != data["stamp"]:
        return None
    got = safe_data(data)
    if got is None:
        return None
    X, _ = got
    metric = sanitize_metric(spec.get("metric", "euclidean"))
    method = sanitize_method(method)
    D = hc.pairwise_matrix(X, metric)
    M = hc.similarity_from_distance(D, metric) if values == "sim" else D
    n = len(X)
    Z = get_Z(cache, method, metric, n)
    if order == "leaves" and Z is not None:
        o = hc.leaf_order(Z)
        how = (f"rows/columns in dendrogram leaf order of "
               f"{hc.LINKAGE_LABEL[method]} · "
               f"{hc.METRIC_LABEL[hc.effective_metric(method, metric)]}")
    else:
        o = np.arange(n)
        how = "rows/columns in point-index order"
        if order == "leaves":
            how += (f" ({hc.LINKAGE_LABEL[method]} · {hc.METRIC_LABEL[metric]} "
                    "is not run yet: press Run to order by its dendrogram)")
            Z = None
        else:
            Z = None
    return M[np.ix_(o, o)], o, metric, Z, how


def matrix_figure(data, spec, values, order, cache, method, k, pair):
    tab = matrix_table(data, spec, values, order, cache, method)
    if tab is None:
        return placeholder_figure("press  ▦ Compute similarity matrix",
                                  "Similarity matrix"), ""
    M, o, metric, Z, how = tab
    n = len(o)
    sim = values == "sim"
    pos = np.empty(n, int)
    pos[o] = np.arange(n)                 # point index -> row/column position
    labels = [str(i) for i in o]
    # cividis is designed for colour-vision deficiency. Bright = close /
    # similar in both views, so the cluster blocks look the same.
    # Axes are categories named by point index (in display order), so hover
    # shows the real point numbers; shapes use the row/column position.
    fig = go.Figure(go.Heatmap(
        z=M.astype(np.float32), x=labels, y=labels,   # float32: smaller payload
        colorscale="Cividis", reversescale=not sim,
        colorbar=dict(title=dict(text="similarity" if sim else "distance",
                                 font=dict(size=16)), tickfont=dict(size=14)),
        hovertemplate="row point %{y}, column point %{x}"
                      "<br>value = %{z:.3f}<extra></extra>",
        text=np.vectorize(lambda v: f"{v:.2f}")(M) if n <= 15 else None,
        texttemplate="%{text}" if n <= 15 else None,
        textfont=dict(size=15 if n <= 10 else 12)))
    shapes = []
    k = int(min(max(int(k or 1), 1), n))
    if Z is not None and k > 1:
        lab = hc.cut_k(Z, n, k)[o]
        for a, b in hc.contiguous_blocks(lab):   # one box per cluster at K
            shapes.append(dict(type="rect", x0=a - .5, x1=b + .5, y0=a - .5,
                               y1=b + .5, line=dict(color="#000", width=2.5)))
    a_b = [valid_index(v, n) for v in (list(pair or []) + [None, None])[:2]]
    if None not in a_b:
        for r, c in ((pos[a_b[0]], pos[a_b[1]]), (pos[a_b[1]], pos[a_b[0]])):
            for col, w in (("#000", 6), ("#fff", 2.5)):
                shapes.append(dict(type="rect", x0=c - .5, x1=c + .5,
                                   y0=r - .5, y1=r + .5,
                                   line=dict(color=col, width=w)))
    kind = "similarities" if sim else "distances"
    base_layout(fig, f"Similarity matrix · {kind} · {hc.METRIC_LABEL[metric]} · "
                     f"n = {n}", f"mat|{data['stamp']}|{order}|{n}")
    ticks = dict(type="category", showticklabels=n <= 30, dtick=1)
    fig.update_layout(shapes=shapes, margin=dict(l=50, r=10, t=60, b=40))
    fig.update_xaxes(showgrid=False, zeroline=False, side="top",
                     tickfont=dict(size=13), **ticks)
    fig.update_yaxes(showgrid=False, zeroline=False, autorange="reversed",
                     scaleanchor="x", scaleratio=1, tickfont=dict(size=13), **ticks)
    formula = (hc.SIMILARITY_FORMULA if sim else hc.DISTANCE_FORMULA)[metric]
    info = [html.Div(formula, className="formula inline"),
            html.Div(how + ("; boxes = the K clusters" if Z is not None and k > 1
                            else ""), className="hint")]
    if sim:
        info.insert(1, html.Div("The slides do not define a similarity "
                                "formula; this is a standard transform of the "
                                "distance.", className="hint"))
    return fig, info


def matrix_csv(data, spec, values, order, cache, method):
    """CSV text of the matrix as displayed (same order and values)."""
    tab = matrix_table(data, spec, values, order, cache, method)
    if tab is None:
        return None
    M, o, metric, _, _ = tab
    lines = ["point," + ",".join(str(i) for i in o)]
    for r, i in enumerate(o):
        lines.append(f"{i}," + ",".join(f"{v:.6g}" for v in M[r]))
    kind = "similarity" if values == "sim" else "distance"
    return "\n".join(lines) + "\n", f"lec3_{kind}_matrix_{hc.METRIC_LABEL[metric].lower()}_n{len(o)}.csv"


# ---------------------------------------------------------------------------
# Manual cluster centres ("anchors") and the replay slider
# ---------------------------------------------------------------------------
ANCHOR_PX = 15        # anchor circle radius in screen pixels


def add_anchors(fig, anchors):
    """Draw the manual cluster centres as draggable, numbered circles.
    They are Plotly *shapes* (pixel-sized, anchored at a data point), and
    the scatter graph has edits.shapePosition on, so they can be dragged.
    Anchor i is drawn in the colour of true cluster i."""
    for i, (x, y) in enumerate(anchors):
        fig.add_shape(
            type="circle", xref="x", yref="y", xsizemode="pixel",
            ysizemode="pixel", xanchor=x, yanchor=y,
            x0=-ANCHOR_PX, x1=ANCHOR_PX, y0=-ANCHOR_PX, y1=ANCHOR_PX,
            fillcolor=hc.PALETTE[i % len(hc.PALETTE)], opacity=0.9,
            line=dict(color="#000", width=3), layer="above")
        # concentric rings start with stacked anchors: fan the labels out
        # so every number stays readable
        stacked = sum(np.hypot(x - ax, y - ay) < 1e-6 for ax, ay in anchors[:i])
        fig.add_annotation(x=x, y=y, text=f"<b>{i + 1}</b>", showarrow=False,
                           font=dict(size=18, color="#fff" if not stacked else "#000"),
                           xshift=34 * stacked, captureevents=False,
                           bgcolor=None if not stacked else "rgba(255,255,255,0.9)")
    # make sure every anchor is inside the visible area
    pts = np.asarray(anchors, float)
    fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="markers",
                             hoverinfo="skip", marker=dict(size=1, opacity=0)))


def parse_anchor_drag(relayout, anchors):
    """Apply a Plotly relayoutData shape drag to the anchor list.
    Dragging a pixel-sized shape reports its new xanchor / yanchor."""
    out = [list(a) for a in anchors]
    if not relayout:
        return out
    for key, val in relayout.items():
        if not key.startswith("shapes[") or val is None:
            continue
        i = int(key[7:key.index("]")])
        prop = key[key.index("].") + 2:]
        if i < len(out) and prop in ("xanchor", "yanchor"):
            out[i][0 if prop == "xanchor" else 1] = float(val)
    return out


def scrub_marks(last):
    """Readable tick marks for the replay slider (0 .. n−1 merges)."""
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100) if last / s <= 8)
    marks = {i: str(i) for i in range(0, last + 1, step)}
    if last % step and last - max(marks) < 0.6 * step:
        marks.pop(max(marks))                 # would collide with the end mark
    marks[last] = str(last)
    return marks


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
def panel(title, *children, cls=""):
    return html.Div([html.H3(title, className="panel-title"), *children],
                    className=f"panel {cls}")


def labeled(label, comp, hint=None):
    return html.Div([html.Label(label, className="ctl-label"), comp] +
                    ([html.Div(hint, className="hint")] if hint else []),
                    className="ctl")


def details(summary, *children, open=False, cls="", **kw):
    """Native <details>: collapsed by default, no callback needed."""
    return html.Details([html.Summary(summary), html.Div(list(children), className="det-body")],
                        open=open, className=f"adv {cls}".strip(), **kw)


def build_layout():
    d0 = make_dataset(DEFAULTS)
    preset_options = (
        [{"label": html.Div([
              html.Div("Custom", className="tile-name"),
              html.Div("your own data", className="tile-desc")]),
          "value": "custom"}]
        + [{"label": html.Div([
              html.Div(hc.PRESET_META[pid]["short"], className="tile-name"),
              html.Div(hc.PRESET_META[pid]["tile_desc"], className="tile-desc")]),
            "value": pid} for pid in hc.PRESET_IDS]
    )
    preset_panel = html.Section([
        html.Div("Prepared examples", className="section-label"),
        dcc.RadioItems(id="preset", value="custom", className="tiles preset-tiles",
                       options=preset_options),
        html.Div([
            html.Span("Shape variant", className="ctl-label"),
            dcc.RadioItems(
                id="shape-variant", value="elongated", inline=True,
                className="radio-big segmented",
                options=[{"label": "Elongated", "value": "elongated"},
                         {"label": "Two moons", "value": "moons"}]),
        ], id="shape-variant-wrap", className="ctl",
           style={"display": "none"}),
        html.Div(id="preset-note", className="preset-note"),
    ], className="presets")

    # ---- left sidebar: three tabs, one visible at a time -----------------
    tab_data = html.Div([
        labeled("Number of points", dcc.Slider(
            id="n-points", min=6, max=300, step=1, value=DEFAULTS.n,
            marks={6: "6", 100: "100", 200: "200", 300: "300"})),
        labeled("True clusters  (Two moons: always 2)", dcc.Slider(
            id="n-clusters", min=1, max=6, step=1, value=DEFAULTS.k,
            marks={i: str(i) for i in range(1, 7)})),
        html.Button("⟳  Generate data", id="btn-generate",
                    className="btn btn-primary wide btn-generate"),
        html.Div(id="data-dirty", className="hint warn"),
        html.Div(d0["desc"], id="data-desc", className="hint"),
        details(
            "Advanced data settings",
            labeled("Cluster spread (noise)", dcc.Slider(
                id="spread", min=0.1, max=2.5, step=0.1, value=DEFAULTS.spread,
                marks={0.1: "0.1", 1: "1", 2: "2", 2.5: "2.5"})),
            labeled("Shape", dcc.Dropdown(
                id="shape", value=DEFAULTS.shape, clearable=False,
                searchable=False,
                options=[{"label": hc.SHAPE_LABEL[s], "value": s}
                         for s in hc.SHAPES])),
            labeled("Outliers (%)", dcc.Slider(
                id="outliers", min=0, max=20, step=1, value=DEFAULTS.outlier_pct,
                marks={0: "0", 5: "5", 10: "10", 20: "20"})),
            html.Div([
                labeled("Random seed", html.Div([
                    dcc.Input(id="seed", type="number", value=DEFAULTS.seed,
                              min=0, max=999999, step=1, className="seed-input"),
                    html.Button("🎲", id="seed-random", className="btn btn-light",
                                title="Random seed"),
                ], className="row-inline")),
                labeled("Cluster centres", dcc.RadioItems(
                    id="center-mode", value="auto", inline=True,
                    className="radio-big segmented",
                    options=[{"label": "Auto", "value": "auto"},
                             {"label": "Manual", "value": "manual"}])),
            ], className="row-inline two-ctl"),
            html.Div(id="center-hint", className="hint note"),
        ),
    ], id="tab-data", className="tab-pane")

    tab_cluster = html.Div([
        html.Div("Cluster distance  d(Ci, Cj)", className="section-label"),
        dcc.RadioItems(
            id="linkage", value="single", className="tiles",
            options=[{"label": html.Div([
                          html.Div(hc.LINKAGE_SHORT_NAME[m], className="tile-name"),
                          html.Div(hc.LINKAGE_TILE_DESC[m], className="tile-desc")]),
                      "value": m} for m in hc.LINKAGES]),
        details(
            "Point-to-point metric",
            labeled("Metric  ‖x − y‖", dcc.RadioItems(
                id="metric", value="euclidean", inline=True, className="radio-big",
                options=[{"label": hc.METRIC_LABEL[m], "value": m}
                         for m in hc.METRICS])),
            html.Div(id="metric-note", className="hint note"),
        ),
        details(
            "What is this? (formula)",
            html.Div(id="formula", className="formula-bar"),
        ),
    ], id="tab-cluster", className="tab-pane", style={"display": "none"})

    tab_tools = html.Div([
        dcc.Checklist(id="measure", value=[], className="radio-big",
                      options=[{"label": " 📏 Measure distance (click 2 points)",
                                "value": "on"}]),
        html.Div([
            html.Label("A", className="ctl-label inline"),
            dcc.Input(id="pt-a", type="number", min=0, step=1, placeholder="#",
                      className="seed-input idx-input", debounce=True),
            html.Label("B", className="ctl-label inline"),
            dcc.Input(id="pt-b", type="number", min=0, step=1, placeholder="#",
                      className="seed-input idx-input", debounce=True),
            html.Button("✕ Clear", id="btn-clear-pair", className="btn btn-light"),
        ], className="bar-group"),
        html.Div(id="measure-readout", className="readout"),
        dcc.Checklist(id="truth", value=[], className="radio-big",
                      options=[{"label": " Show true labels (marker shape)",
                                "value": "on"}]),
        html.Button("⤓ Export all 5", id="btn-export", className="btn btn-light"),
        html.Div(id="export-msg", className="hint"),
    ], id="tab-tools", className="tab-pane", style={"display": "none"})

    sidebar = html.Aside([
        dcc.RadioItems(id="side-tab", value="data", inline=True,
                       className="tabbar",
                       options=[{"label": "Data", "value": "data"},
                                {"label": "Clustering", "value": "cluster"},
                                {"label": "Tools", "value": "tools"}]),
        tab_data, tab_cluster, tab_tools,
    ], className="sidebar")

    # ---- main: Run row (essentials), Advanced run options, plots, K ------
    run_bar = html.Div([
        html.Div([
            html.Button("▶ Run", id="btn-run", className="btn btn-primary"),
            html.Button("▶ Play", id="btn-play", className="btn", title="Play / pause"),
            html.Div(id="status", className="status"),
        ], className="run-row"),
        details(
            "Advanced",
            html.Div([
                html.Button("Run all 5", id="btn-runall", className="btn btn-light"),
                html.Div(id="badges", className="badges"),
                dcc.RadioItems(id="mode", value="final", inline=True,
                               className="radio-big",
                               options=[{"label": "Final result", "value": "final"},
                                        {"label": "Animate", "value": "animate"}]),
            ], className="bar-group"),
            html.Div([
                html.Button("⏮", id="btn-reset", className="btn btn-light icon", title="Reset"),
                html.Button("◀", id="btn-back", className="btn btn-light icon", title="Step back"),
                html.Button("▶|", id="btn-fwd", className="btn btn-light icon", title="Step forward"),
                html.Div(labeled("Speed (merges/s)", dcc.Slider(
                    id="speed", min=1, max=6, step=1, value=3,
                    marks={k: f"{v:g}" for k, v in SPEEDS.items()})), className="speed"),
                html.Div(labeled("Replay: merge step", dcc.Slider(
                    id="scrub", min=0, max=len(d0["X"]) - 1, step=1,
                    value=len(d0["X"]) - 1, updatemode="drag", disabled=True,
                    marks=scrub_marks(len(d0["X"]) - 1))), className="scrub"),
            ], className="bar-group anim-controls", id="anim-controls"),
            cls="run-adv",
        ),
    ], className="run-bar")

    k_bar = html.Div([
        html.Div(labeled("K: cut the dendrogram into K clusters", dcc.Slider(
            id="k", min=1, max=20, step=1, value=DEFAULTS.k,
            marks={i: str(i) for i in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20)})),
            className="k-slider"),
        html.Div([
            html.Div("ARI: –", id="ari", className="ari"),
            html.Div("silhouette: –", id="sil", className="sil"),
        ], className="scores"),
    ], className="k-bar")

    view_bar = html.Div([
        dcc.RadioItems(id="right-view", value="dendro", inline=True,
                       className="tabbar",
                       options=[{"label": "Dendrogram", "value": "dendro"},
                                {"label": "Similarity matrix", "value": "matrix"},
                                {"label": "Silhouette", "value": "sil"}]),
    ], className="view-bar")
    matrix_bar = html.Div([
        html.Button("▦ Compute similarity matrix", id="btn-matrix",
                    className="btn btn-light small"),
        html.Div([
            html.Span("Values:", className="ctl-label inline"),
            dcc.RadioItems(id="mat-values", value="dist", inline=True,
                           className="radio-big",
                           options=[{"label": "Distances (proximity)", "value": "dist"},
                                    {"label": "Similarities", "value": "sim"}]),
        ], className="bar-group"),
        html.Div([
            html.Span("Order:", className="ctl-label inline"),
            dcc.RadioItems(id="mat-order", value="leaves", inline=True,
                           className="radio-big",
                           options=[{"label": "Dendrogram leaves", "value": "leaves"},
                                    {"label": "Point index", "value": "index"}]),
            html.Button("⤓ CSV", id="btn-csv", className="btn btn-light small"),
        ], className="bar-group"),
        html.Div(id="matrix-info", className="matrix-info"),
    ], id="matrix-bar", className="matrix-bar", style={"display": "none"})
    return html.Div([
        dcc.Store(id="data", data=d0),
        dcc.Store(id="cache", data={}),
        dcc.Store(id="step", data=0),
        dcc.Store(id="playing", data=False),
        dcc.Store(id="anchors", data=None),           # manual cluster centres
        dcc.Store(id="pair", data=[None, None]),      # two-point distance: A, B
        dcc.Store(id="matrix-spec", data=None),       # metric + data stamp
        dcc.Download(id="dl-csv"),
        dcc.Interval(id="tick", interval=500, disabled=True),
        dcc.Download(id="dl-png"),
        dcc.Download(id="dl-pdf"),
        html.Header([
            html.H1("Hierarchical clustering"),
            html.Div("094700 Intro to Data Science & Engineering · Lecture 3 · "
                     "Dr. Tomer Harari Hamam", className="sub"),
        ]),
        preset_panel,
        html.Div([
            sidebar,
            html.Main([
                run_bar,
                html.Div([
                    dcc.Graph(id="scatter", className="graph",
                              # shapePosition: the manual-centre anchors are
                              # Plotly shapes, so they can be dragged
                              config={"displaylogo": False,
                                      "edits": {"shapePosition": True}}),
                    html.Div([
                        view_bar,
                        dcc.Graph(id="dendro", className="graph fill",
                                  config={"displaylogo": False}),
                        matrix_bar,
                        dcc.Graph(id="matrix-graph", className="graph fill",
                                  config={"displaylogo": False, "responsive": True},
                                  style={"display": "none"}),
                        html.Div([
                            html.Div([
                                html.Span("— —  cluster coefficient (one cluster)",
                                          className="sil-key cluster-coeff"),
                                html.Span("— —  clustering coefficient (all points)",
                                          className="sil-key clustering-coeff"),
                            ], id="sil-legend", className="sil-legend"),
                            details(
                                "What is this?",
                                html.Div([
                                    html.Span("Silhouette", className="f-name"),
                                    html.Span(hc.SILHOUETTE_FORMULA[0], className="f-math"),
                                    html.Span(hc.SILHOUETTE_FORMULA[1], className="f-words"),
                                ], className="formula-bar sil-formula"),
                                html.Div(
                                    "Each cluster’s bars form its silhouette (Rousseeuw, 1987).  "
                                    "Hover a bar to see a(i), b(i) and s, and to highlight the point.",
                                    id="sil-caption", className="sil-caption"),
                            ),
                        ], id="sil-bar", className="sil-bar", style={"display": "none"}),
                        dcc.Graph(id="sil-graph", className="graph fill",
                                  config={"displaylogo": False, "responsive": True},
                                  clear_on_unhover=True,
                                  style={"display": "none"}),
                    ], className="right-cell"),
                ], className="graphs"),
                k_bar,
                html.Img(id="export-preview", className="export-preview"),
            ], className="main"),
        ], className="body"),
    ], className="app")


app = Dash(__name__, title="Lecture 3 · Hierarchical clustering",
           assets_folder=str(HERE / "assets"))
server = app.server          # WSGI entry: gunicorn app:server
app.layout = build_layout


@app.callback(Output("tab-data", "style"), Output("tab-cluster", "style"),
              Output("tab-tools", "style"), Input("side-tab", "value"))
def side_tabs(tab):
    """Only one settings group is visible at a time."""
    hide, show = {"display": "none"}, {}
    if tab == "cluster":
        return hide, show, hide
    if tab == "tools":
        return hide, hide, show
    return show, hide, hide


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
@app.callback(Output("seed", "value", allow_duplicate=True), Input("seed-random", "n_clicks"),
              prevent_initial_call=True)
def random_seed(_):
    return int(np.random.default_rng().integers(0, 100000))


@app.callback(
    Output("metric", "options"), Output("metric-note", "children"),
    Output("formula", "children"), Input("linkage", "value"))
def linkage_ui(method):
    method = sanitize_method(method)
    locked = method in hc.EUCLID_ONLY
    opts = [{"label": hc.METRIC_LABEL[m], "value": m,
             "disabled": locked and m != "euclidean"} for m in hc.METRICS]
    note = ("🔒 Euclidean only: defined via means μ and SSE = Σ‖x − μ‖², "
            "which need Euclidean space."
            if locked else "")
    formula, words = hc.LINKAGE_FORMULA[method]
    return opts, note, [html.Span(f"{hc.LINKAGE_LABEL[method]}:", className="f-name"),
                        html.Span(formula, className="f-math"),
                        html.Span(words, className="f-words")]


@app.callback(
    Output("data-dirty", "children"),
    Input("n-points", "value"), Input("n-clusters", "value"),
    Input("spread", "value"), Input("shape", "value"),
    Input("outliers", "value"), Input("seed", "value"), Input("data", "data"),
    Input("center-mode", "value"), Input("anchors", "data"))
def dirty(n, k, s, shape, out, seed, data, center_mode="auto", anchors=None):
    p = data["params"]
    cur = dict(n=n, k=k, spread=s, shape=shape, outlier_pct=out, seed=seed)
    changed = any(str(cur[key]) != str(p[key]) and
                  not (isinstance(p[key], float) and cur[key] is not None
                       and abs(float(cur[key]) - p[key]) < 1e-9)
                  for key in cur)
    want = anchors if center_mode == "manual" else None
    have = p.get("centers")
    if (want is None) != (have is None):
        changed = True
    elif want is not None and (np.shape(want) != np.shape(have)
                               or not np.allclose(want, have)):
        changed = True
    return "⚠ Changed: press Generate data to apply." if changed else ""


def params_from_inputs(n, k, spread, shape, out, seed, centers=None):
    """Build DataParams from callback inputs and clamp to the UI ranges."""
    return hc.clamp_params(hc.DataParams(
        n=n, k=k, spread=spread, shape=shape,
        outlier_pct=out, seed=seed, centers=centers))


@app.callback(
    Output("data", "data"), Output("cache", "data"),
    Output("step", "data"), Output("playing", "data"),
    Output("k", "value"), Output("k", "max"), Output("data-desc", "children"),
    Output("dl-png", "data"), Output("dl-pdf", "data"),
    Output("export-preview", "src"), Output("export-msg", "children"),
    Input("btn-generate", "n_clicks"), Input("btn-run", "n_clicks"),
    Input("btn-runall", "n_clicks"), Input("btn-export", "n_clicks"),
    State("n-points", "value"), State("n-clusters", "value"),
    State("spread", "value"), State("shape", "value"),
    State("outliers", "value"), State("seed", "value"),
    State("data", "data"), State("cache", "data"),
    State("linkage", "value"), State("metric", "value"),
    State("mode", "value"), State("k", "value"),
    State("center-mode", "value"), State("anchors", "data"),
    prevent_initial_call=True)
def actions(_g, _r, _ra, _e, n, k, spread, shape, out, seed,
            data, cache, method, metric, mode, kval,
            center_mode="auto", anchors=None):
    t = ctx.triggered_id
    nu = no_update
    if t == "btn-generate":
        p = params_from_inputs(n, k, spread, shape, out, seed)
        if center_mode == "manual" and anchors is not None:
            trial = params_from_inputs(n, k, spread, shape, out, seed,
                                       centers=anchors)
            if trial.centers is not None and len(trial.centers) == hc.true_cluster_count(trial):
                p = trial
        d = make_dataset(p)
        kmax = int(min(20, p.n))
        return (d, {}, 0, False, min(hc.true_cluster_count(p), kmax), kmax,
                d["desc"], nu, nu, None, "")
    got = safe_data(data)
    if got is None:
        return (nu,) * 11
    X, _ = got
    method, metric = sanitize_method(method), sanitize_metric(metric)
    nn = len(X)
    if t == "btn-run":
        cache = run_into_cache(cache, X, method, metric)
        if mode == "animate":
            return (nu, cache, 0, True, nu, nu, nu, nu, nu, nu, nu)
        return (nu, cache, nn - 1, False, nu, nu, nu, nu, nu, nu, nu)
    if t == "btn-runall":
        for m in hc.LINKAGES:
            cache = run_into_cache(cache, X, m, metric)
        return (nu, cache, nn - 1, False, nu, nu, nu, nu, nu, nu, nu)
    if t == "btn-export":
        cache, png, pdf, base, computed, wrote = do_export(data, cache, metric, kval)
        if png is None:
            return (nu,) * 11
        extra = (f" · computed for export: "
                 f"{', '.join(hc.LINKAGE_SHORT[m] for m in computed)}"
                 if computed else " · all 5 were already cached")
        msg = ((f"Saved exports/{base}.png and .pdf" if wrote
                else f"Downloaded {base}.png and .pdf") + extra)
        src = "data:image/png;base64," + base64.b64encode(png).decode()
        return (nu, cache, nu, nu, nu, nu, nu,
                dcc.send_bytes(png, f"{base}.png"),
                dcc.send_bytes(pdf, f"{base}.pdf"), src, msg)
    return (nu,) * 11



def playback_step(trigger, step, playing, n, mode):
    """Pure state transition for the playback controls."""
    last = n - 1
    step = int(step or 0)
    if trigger == "mode":
        return (0, False) if mode == "animate" else (last, False)
    if trigger == "btn-reset":
        return 0, False
    if trigger == "btn-back":
        return max(step - 1, 0), False
    if trigger == "btn-fwd":
        return min(step + 1, last), False
    if trigger == "btn-play":
        if playing:
            return step, False
        return (0 if step >= last else step), True
    if trigger == "tick":
        if not playing:
            return step, False
        nxt = min(step + 1, last)
        return nxt, nxt < last
    return step, playing


@app.callback(
    Output("step", "data", allow_duplicate=True),
    Output("playing", "data", allow_duplicate=True),
    Output("mode", "value"),
    Input("tick", "n_intervals"), Input("btn-play", "n_clicks"),
    Input("btn-back", "n_clicks"), Input("btn-fwd", "n_clicks"),
    Input("btn-reset", "n_clicks"), Input("mode", "value"), Input("k", "value"),
    State("step", "data"), State("playing", "data"), State("data", "data"),
    prevent_initial_call=True)
def playback(_t, _p, _b, _f, _r, mode, _k, step, playing, data):
    trig = ctx.triggered_id
    got = safe_data(data)
    if got is None:
        return no_update, no_update, no_update
    n = len(got[0])
    new_mode = no_update
    if trig == "k":
        # Moving K means "show me the cut": stop any animation and show the
        # full tree with the cut line (no recomputation, just a redraw).
        if mode == "animate":
            return n - 1, False, "final"
        return no_update, no_update, no_update
    if trig in ("btn-play", "btn-back", "btn-fwd", "btn-reset") and mode != "animate":
        new_mode = "animate"          # pressing a playback button switches mode
        if trig == "btn-play":
            return 0, True, new_mode
        mode = "animate"
    s, p = playback_step(trig, step, playing, n, mode)
    if trig == "tick":
        # A timer tick may still be in flight after Pause was pressed. It
        # must never switch playing back ON, only stop it at the last merge.
        return s, (no_update if p else False), new_mode
    return s, p, new_mode


@app.callback(Output("tick", "disabled"), Output("tick", "interval"),
              Output("btn-play", "children"),
              Input("playing", "data"), Input("speed", "value"))
def timer(playing, speed):
    return (not playing, int(1000 / SPEEDS.get(speed, 2)),
            "⏸ Pause" if playing else "▶ Play")


@app.callback(
    Output("scatter", "figure"), Output("dendro", "figure"),
    Output("status", "children"), Output("ari", "children"),
    Output("badges", "children"), Output("btn-run", "children"),
    Output("sil", "children"), Output("sil-graph", "figure"),
    Input("data", "data"), Input("cache", "data"), Input("linkage", "value"),
    Input("metric", "value"), Input("mode", "value"), Input("step", "data"),
    Input("k", "value"), Input("truth", "value"),
    Input("measure", "value"), Input("pair", "data"),
    Input("center-mode", "value"), Input("anchors", "data"))
def render(data, cache, method, metric, mode, step, k, truth,
           measure_on=None, pair=None, center_mode="auto", anchors=None):
    method, metric = sanitize_method(method), sanitize_metric(metric)
    meas = measure_spec(data, pair, measure_on, metric)
    sc, dd, status, ari_txt, sil_txt, sil_fig = build_view(
        data, cache, method, metric, mode, step, k,
        "on" in (truth or []), meas)
    if center_mode == "manual" and anchors:
        add_anchors(sc, anchors)
    badges = [html.Span("cached:", className="badge-label")]
    for m in hc.LINKAGES:
        ok = hc.cache_key(m, metric) in (cache or {})
        cls = "pill on" if ok else "pill"
        if m == method:
            cls += " current"
        em = hc.METRIC_LABEL[hc.effective_metric(m, metric)]
        # A cached pill is a real button: one click shows that result.
        badges.append(html.Button(
            ("✓ " if ok else "· ") + hc.LINKAGE_SHORT[m],
            id={"type": "pill", "method": m}, className=cls, disabled=not ok,
            title=(f"Show the cached {hc.LINKAGE_LABEL[m]} · {em} result"
                   if ok else f"{hc.LINKAGE_LABEL[m]} · {em}: not run yet")))
    run_label = ("↻ Rerun" if hc.cache_key(method, metric) in (cache or {})
                 else "▶ Run")
    return sc, dd, status, ari_txt, badges, run_label, sil_txt, sil_fig


# ---------------------------------------------------------------------------
# Two-point distance
# ---------------------------------------------------------------------------
@app.callback(
    Output("pair", "data"), Output("pt-a", "value"), Output("pt-b", "value"),
    Output("measure", "value"),
    Input("scatter", "clickData"), Input("pt-a", "value"), Input("pt-b", "value"),
    Input("btn-clear-pair", "n_clicks"), Input("data", "data"),
    State("measure", "value"), State("pair", "data"),
    prevent_initial_call=True)
def pick_points(click, a, b, _clear, data, measure_on, pair):
    """Clicks fill A, then B; a third click starts a new pair. Typing an
    index also works (and turns measuring on). New data clears the pair."""
    t = ctx.triggered_id
    nu = no_update
    n = len(data["X"])
    if t in ("btn-clear-pair", "data"):
        return [None, None], None, None, nu
    if t == "scatter":
        if "on" not in (measure_on or []) or not click or not click.get("points"):
            return nu, nu, nu, nu
        cd = click["points"][0].get("customdata")
        idx = valid_index(cd[0] if isinstance(cd, list) else cd, n)
        if idx is None:
            return nu, nu, nu, nu
        pa, pb = (list(pair or []) + [None, None])[:2]
        if pa is None:
            pa = idx
        elif pb is None and idx != pa:
            pb = idx
        elif pb is not None:              # third click: start a new pair
            pa, pb = idx, None
        return [pa, pb], pa, pb, nu
    # typed indices
    pa, pb = valid_index(a, n), valid_index(b, n)
    turn_on = ["on"] if (pa is not None or pb is not None) else nu
    return [pa, pb], nu, nu, turn_on


@app.callback(Output("measure-readout", "children"),
              Input("pair", "data"), Input("measure", "value"),
              Input("metric", "value"), Input("data", "data"))
def measure_readout(pair, measure_on, metric, data):
    if "on" not in (measure_on or []):
        return ""
    sp = measure_spec(data, pair, measure_on, metric)
    n = len(data["X"])
    if sp is None:
        return f"Click a point for A (or type an index 0–{n - 1})."
    if sp["d"] is None:
        return "Now click a second point for B."
    X, _ = unpack(data)
    # one line, large type: the metric, then the worked computation
    return [html.Span(hc.METRIC_LABEL[metric], className="readout-tag"),
            html.Span(hc.distance_steps(X, sp["a"], sp["b"], metric),
                      className="readout-line")]


# ---------------------------------------------------------------------------
# Similarity matrix
# ---------------------------------------------------------------------------
@app.callback(Output("matrix-spec", "data"), Output("right-view", "value"),
              Input("btn-matrix", "n_clicks"),
              State("metric", "value"), State("data", "data"),
              prevent_initial_call=True)
def compute_matrix(_n, metric, data):
    """Remember which metric/data the matrix is for, and show it."""
    return {"metric": metric, "stamp": data["stamp"]}, "matrix"


@app.callback(Output("dendro", "style"), Output("matrix-graph", "style"),
              Output("matrix-bar", "style"),
              Output("sil-graph", "style"), Output("sil-bar", "style"),
              Input("right-view", "value"))
def right_panel(view):
    hide, show = {"display": "none"}, {}
    if view == "matrix":
        return hide, show, show, hide, hide
    if view == "sil":
        return hide, hide, hide, show, show
    return show, hide, hide, hide, hide


@app.callback(Output("scatter", "figure", allow_duplicate=True),
              Input("sil-graph", "hoverData"), State("scatter", "figure"),
              prevent_initial_call=True)
def highlight_sil_point(hover, fig):
    """Hovering a silhouette bar rings that point on the scatter plot."""
    if fig is None:
        return no_update
    return apply_sil_hover(fig, hover)


@app.callback(
    Output("matrix-graph", "figure"), Output("matrix-info", "children"),
    Input("right-view", "value"), Input("matrix-spec", "data"),
    Input("mat-values", "value"), Input("mat-order", "value"),
    Input("data", "data"), Input("cache", "data"), Input("linkage", "value"),
    Input("metric", "value"), Input("k", "value"), Input("pair", "data"),
    Input("measure", "value"))
def matrix_view(view, spec, values, order, data, cache, method, metric, k,
                pair, measure_on):
    if view != "matrix":
        return no_update, no_update     # hidden: skip the work
    fig, info = matrix_figure(data, spec, values, order, cache, method, k,
                              pair if "on" in (measure_on or []) else None)
    if spec and spec.get("stamp") == data["stamp"] and spec["metric"] != metric:
        info = [html.Div(f"Matrix computed for {hc.METRIC_LABEL[spec['metric']]}; "
                         f"the metric is now {hc.METRIC_LABEL[metric]}. Press "
                         "Compute similarity matrix to update.",
                         className="hint warn")] + list(info or [])
    return fig, info


@app.callback(Output("dl-csv", "data"), Input("btn-csv", "n_clicks"),
              State("matrix-spec", "data"), State("mat-values", "value"),
              State("mat-order", "value"), State("data", "data"),
              State("cache", "data"), State("linkage", "value"),
              prevent_initial_call=True)
def download_csv(_n, spec, values, order, data, cache, method):
    out = matrix_csv(data, spec, values, order, cache, method)
    if out is None:
        return no_update
    text, name = out
    return dcc.send_string(text, name)


# ---------------------------------------------------------------------------
# Clickable cached pills
# ---------------------------------------------------------------------------
@app.callback(Output("linkage", "value", allow_duplicate=True),
              Output("mode", "value", allow_duplicate=True),
              Output("playing", "data", allow_duplicate=True),
              Input({"type": "pill", "method": ALL}, "n_clicks"),
              prevent_initial_call=True)
def pill_click(_clicks):
    """Clicking a cached pill selects that method and shows its cached
    final result at once (no recomputation)."""
    trig = ctx.triggered_id
    if not trig or not any(t.get("value") for t in ctx.triggered):
        return no_update, no_update, no_update   # pills were just redrawn
    return sanitize_method(trig["method"]), "final", False


# ---------------------------------------------------------------------------
# Manual cluster centres
# ---------------------------------------------------------------------------
@app.callback(
    Output("anchors", "data"),
    Input("center-mode", "value"), Input("n-clusters", "value"),
    Input("shape", "value"), Input("scatter", "relayoutData"),
    State("anchors", "data"), State("n-points", "value"),
    State("spread", "value"), State("outliers", "value"), State("seed", "value"),
    prevent_initial_call=True)
def update_anchors(mode, k, shape, relayout, anchors, n, spread, out, seed):
    """Keep one anchor per true cluster. New anchors start where Auto mode
    would put that centre, so Manual + untouched anchors = Auto's data."""
    if mode != "manual":
        return no_update
    p = params_from_inputs(n, k, spread, shape, out, seed)
    kc = hc.true_cluster_count(p)
    cur = [list(map(float, a)) for a in (anchors or [])]
    if ctx.triggered_id == "scatter":
        if not relayout or not any(key.startswith("shapes[") for key in relayout):
            return no_update                  # zoom/pan etc.: ignore
        cur = parse_anchor_drag(relayout, cur)
    auto = hc.auto_centers(p).tolist()
    cur = cur[:kc] + auto[len(cur):kc]
    return [[round(x, 4), round(y, 4)] for x, y in cur]


CENTER_HINT = {
    "blobs": "anchor = blob centre",
    "aniso": "anchor = blob centre",
    "moons": "anchor = mean of each moon",
    "circles": "anchor = ring centre (1 = innermost); they start stacked",
}


@app.callback(Output("center-hint", "children"),
              Input("center-mode", "value"), Input("shape", "value"))
def center_hint(mode, shape):
    if mode != "manual":
        return ""
    hint = CENTER_HINT.get(shape, CENTER_HINT["blobs"])
    return (f"✋ Drag the numbered anchors on the plot, then Generate. "
            f"{hint.capitalize()}.")


# ---------------------------------------------------------------------------
# Replay slider (kept in sync with the step counter)
# ---------------------------------------------------------------------------
@app.callback(
    Output("step", "data", allow_duplicate=True),
    Output("playing", "data", allow_duplicate=True),
    Output("scrub", "value"), Output("scrub", "max"), Output("scrub", "marks"),
    Output("scrub", "disabled"),
    Input("scrub", "value"), Input("step", "data"), Input("mode", "value"),
    Input("data", "data"),
    prevent_initial_call=True)
def replay_slider(scrub, step, mode, data):
    """Dragging the slider jumps to that merge (and pauses); otherwise the
    slider follows the step counter (autoplay, ◀ ▶|, reset, Run)."""
    got = safe_data(data)
    if got is None:
        return no_update, no_update, no_update, no_update, no_update, no_update
    last = len(got[0]) - 1
    marks = scrub_marks(last)
    disabled = mode != "animate"
    if ctx.triggered_id == "scrub":
        if disabled or scrub is None:
            return no_update, no_update, no_update, last, marks, disabled
        return int(min(max(scrub, 0), last)), False, no_update, last, marks, disabled
    s = int(min(max(int(step or 0), 0), last))
    return no_update, no_update, s, last, marks, disabled


# ---------------------------------------------------------------------------
# Prepared examples
# ---------------------------------------------------------------------------
@app.callback(
    Output("data", "data", allow_duplicate=True),
    Output("cache", "data", allow_duplicate=True),
    Output("step", "data", allow_duplicate=True),
    Output("playing", "data", allow_duplicate=True),
    Output("k", "value", allow_duplicate=True),
    Output("k", "max", allow_duplicate=True),
    Output("data-desc", "children", allow_duplicate=True),
    Output("n-points", "value"),
    Output("n-clusters", "value"),
    Output("spread", "value"),
    Output("shape", "value"),
    Output("outliers", "value"),
    Output("seed", "value", allow_duplicate=True),
    Output("linkage", "value", allow_duplicate=True),
    Output("metric", "value"),
    Output("center-mode", "value"),
    Output("anchors", "data", allow_duplicate=True),
    Input("preset", "value"),
    Input("shape-variant", "value"),
    prevent_initial_call=True)
def load_preset(preset_id, variant="elongated"):
    """Load a prepared example: fixed points, suggested K and linkage,
    empty cache. Custom leaves the current data alone (Generate is how
    you go back to ordinary random data)."""
    nu = no_update
    if not preset_id or preset_id == "custom" or preset_id not in hc.PRESET_IDS:
        return (nu,) * 17
    d = make_preset_dataset(preset_id, variant)
    p = d["params"]
    n = int(p["n"])
    k_sugg = int(hc.PRESET_META[preset_id]["k"])
    kmax = int(min(20, n))
    method = hc.PRESET_META[preset_id]["method"]
    return (d, {}, 0, False, min(k_sugg, kmax), kmax, d["desc"],
            n, int(p["k"]), float(p["spread"]), p["shape"],
            float(p["outlier_pct"]), int(p["seed"]),
            method, "euclidean", "auto", None)


@app.callback(
    Output("preset", "value", allow_duplicate=True),
    Input("btn-generate", "n_clicks"),
    prevent_initial_call=True)
def custom_after_generate(_):
    """Generate always leaves prepared-example mode, even if the sliders
    still show the last preset's settings."""
    return "custom"


@app.callback(
    Output("preset-note", "children"),
    Output("shape-variant-wrap", "style"),
    Input("preset", "value"),
    Input("shape-variant", "value"))
def preset_note_ui(preset_id, variant="elongated"):
    note = hc.preset_note(preset_id, variant)
    style = ({"display": "block"} if preset_id == "shape"
             else {"display": "none"})
    return (note or ""), style


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--open", action="store_true",
                    help="also open the app in the default web browser")
    a = ap.parse_args()
    url = f"http://{a.host}:{a.port}"
    print(f"\n  Lecture 3 clustering demo →  {url}\n"
          "  (open it in Chrome/Safari; press Ctrl+C here to stop)\n", flush=True)
    if a.open:
        import threading
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host=a.host, port=a.port, debug=a.debug)
