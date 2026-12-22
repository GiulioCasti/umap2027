"""The figures of the paper, one function each, drawn from the tables of :mod:`pipeline.analysis`.

The notebook ``02_modelli`` calls them, shows them and saves them (:func:`save`, PNG and PDF, in
``results/<stage>/figures/``). Labels are in English, for the paper. Drawing functions shared by the figures:
:func:`points` (a value with its 95% interval per row), :func:`bars`, :func:`lines` (a value along ordered
categories) and :func:`shares` (the gate's weights as 100% bars).

- RQ1: :func:`hit_curve`, :func:`experts_alone`.
- RQ2: :func:`weights_and_ablations`.
- RQ3: :func:`weights_by_experience`, :func:`losses_by_experience`, :func:`weights_by_role`; :func:`weights_by_type`.
- Robustness: :func:`by_quarter`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from pipeline import analysis as A
from pipeline import evaluation as V

#: Model name in ``summary.csv`` → (label, colour); colours from the Okabe–Ito palette (colour-blind safe), fixed
#: per model in every figure.
MODELS = {
    "random": ("Random", "#999999"),
    "LightGBM without history": ("LightGBM without history", "#009E73"),
    "LightGBM": ("LightGBM", "#E69F00"),
    "AttentionMoE": ("Attention MoE", "#0072B2"),
    "Attention": ("Single-context transformer", "#CC79A7"),
    "AttentionMoE split": ("Attention MoE split by angel", "#56B4E9"),
    "AttentionMoE shared gate": ("Attention MoE, one gate for all", "#F0E442"),
}
#: Source → (label, colour).
SOURCES = {
    "person": ("Person", "#D55E00"),
    "org": ("Fund", "#0072B2"),
    "network": ("Network", "#009E73"),
    "market": ("Market", "#999999"),
}
#: Role group (:func:`.evaluation.groups`) → (label, colour).
ROLES = {
    "partner": ("Partner", "#000000"),
    "investment": ("Investment team", "#E69F00"),
    "other": ("Other role", "#56B4E9"),
    "unknown": ("Role unknown", "#999999"),
    V.NO_FUND: ("No fund (angel)", "#CC79A7"),
}
WINDOW_COLORS = {"W1": "#3B3B3B", "W2": "#A0A0A0"}
STYLE = {
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
}


def _legend(fig, ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if len(labels) > 1:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), bbox_to_anchor=(0.5, 1.0))


def points(df: pl.DataFrame, y: str, hue: str, panel: str, colors: dict, xlabel: str, ref: float | None = 0.0):
    """One row per value of ``y`` (in order of appearance), one marker per value of ``hue`` (offset vertically),
    one panel per value of ``panel``: ``value`` with the interval ``lo``–``hi``; a line at ``ref`` (None: none)."""
    with plt.rc_context(STYLE):
        panels, ys, hues = (df[c].unique(maintain_order=True).to_list() for c in (panel, y, hue))
        h = 0.35 * len(ys) * max(1.0, len(hues) ** 0.6) + 0.9
        fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels) + 1.4, h), sharey=True, squeeze=False)
        off = np.linspace(-0.22, 0.22, len(hues)) if len(hues) > 1 else [0.0]
        for ax, pv in zip(axes[0], panels, strict=True):
            for o, hv in zip(off, hues, strict=True):
                d = df.filter((pl.col(panel) == pv) & (pl.col(hue) == hv))
                v = d["value"].to_numpy()
                err = [v - d["lo"].to_numpy(), d["hi"].to_numpy() - v]
                yy = [ys.index(x) + o for x in d[y]]
                ax.errorbar(v, yy, xerr=err, fmt="o", ms=3.5, lw=1.1, color=colors.get(hv, "#333333"), label=str(hv))
            if ref is not None:
                ax.axvline(ref, color="#555555", lw=0.8)
            ax.set_title(str(pv))
            ax.set_xlabel(xlabel)
            ax.grid(axis="y", visible=False)
        axes[0][0].set_yticks(range(len(ys)), [str(v) for v in ys])
        axes[0][0].invert_yaxis()
        _legend(fig, axes[0][0])
        fig.tight_layout()
    return fig


def bars(df: pl.DataFrame, y: str, hue: str, panel: str, colors: dict, xlabel: str, base: float):
    """One group of horizontal bars per value of ``y`` (in order of appearance), one bar per value of ``hue``, one
    panel per value of ``panel``: each bar starts at ``base`` (a dashed line) and ends at ``value``, written beside it."""
    with plt.rc_context(STYLE):
        panels, ys, hues = (df[c].unique(maintain_order=True).to_list() for c in (panel, y, hue))
        fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 0.32 * len(ys) * len(hues) + 1.0),
                                 sharey=True, sharex=True, squeeze=False)  # fmt: skip
        hgt = 0.8 / len(hues)
        off = (np.arange(len(hues)) - (len(hues) - 1) / 2) * hgt
        for ax, pv in zip(axes[0], panels, strict=True):
            for o, hv in zip(off, hues, strict=True):
                d = df.filter((pl.col(panel) == pv) & (pl.col(hue) == hv))
                yy = [ys.index(x) + o for x in d[y]]
                v = d["value"].to_numpy()
                ax.barh(yy, v - base, left=base, height=hgt * 0.9, color=colors.get(hv, "#333333"), label=str(hv))
                for yi, vi in zip(yy, v, strict=True):
                    ax.text(vi + 0.005, yi, f"{vi:.2f}", va="center", fontsize=7)
            ax.axvline(base, color="#555555", lw=0.8, ls="--")
            ax.set_xlim(base, 1.0)
            ax.set_title(str(pv))
            ax.set_xlabel(xlabel)
            ax.grid(axis="y", visible=False)
        axes[0][0].set_yticks(range(len(ys)), [str(v) for v in ys])
        axes[0][0].invert_yaxis()
        _legend(fig, axes[0][0])
        fig.tight_layout()
    return fig


def lines(df: pl.DataFrame, x: str, hue: str, panel: str, colors: dict, ylabel: str, xlabel: str, ylim=None, ref=None):
    """``value`` along the categories of ``x`` (in their order, per panel), one line per ``hue`` with its interval
    ``lo``–``hi`` as a band, one panel per ``panel``; ``ylim`` fixes the y axis (default: fitted to the data),
    ``ref`` draws a horizontal line."""
    with plt.rc_context(STYLE):
        panels, hues = (df[c].unique(maintain_order=True).to_list() for c in (panel, hue))
        fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 2.6), sharey=True, squeeze=False)
        for ax, pv in zip(axes[0], panels, strict=True):
            xs = df.filter(pl.col(panel) == pv)[x].unique().sort().to_list()  # each panel its own
            for hv in hues:
                d = df.filter((pl.col(panel) == pv) & (pl.col(hue) == hv))
                xx = [xs.index(v) for v in d[x]]
                c = colors.get(hv, "#333333")
                ax.plot(xx, d["value"], color=c, lw=1.6, marker="o", ms=3, label=str(hv))
                ax.fill_between(xx, d["lo"], d["hi"], color=c, alpha=0.15, lw=0)
            ax.set_xticks(range(len(xs)), [str(v) for v in xs])
            ax.set_title(str(pv))
            ax.set_xlabel(xlabel)
            if ylim is not None:
                ax.set_ylim(*ylim)
            if ref is not None:
                ax.axhline(ref, color="#555555", lw=0.8)
        axes[0][0].set_ylabel(ylabel)
        _legend(fig, axes[0][0])
        fig.tight_layout()
    return fig


def shares(df: pl.DataFrame, group: str, panel: str, sources: tuple[str, ...] = ("person", "org", "network")):
    """The gate's mean weights ``w_<source>`` as 100% horizontal bars, one per value of ``group`` (with its
    ``events``, written at its right), one panel per ``panel``; a share of 8% or more is written on its bar."""
    with plt.rc_context(STYLE):
        panels = df[panel].unique(maintain_order=True).to_list()
        groups = df[group].unique(maintain_order=True).to_list()
        fig, axes = plt.subplots(
            1, len(panels), figsize=(3.3 * len(panels) + 1.6, 0.32 * len(groups) + 1.0), sharey=True, squeeze=False
        )
        for ax, pv in zip(axes[0], panels, strict=True):
            d = df.filter(pl.col(panel) == pv)
            yy = [groups.index(v) for v in d[group]]
            left = np.zeros(d.height)
            for s in sources:
                w = d[f"w_{s}"].to_numpy()
                label, c = SOURCES[s]
                ax.barh(yy, w, left=left, height=0.7, color=c, edgecolor="white", linewidth=1, label=label)
                for yi, li, wi in zip(yy, left, w, strict=True):
                    if wi >= 0.08:
                        ax.text(li + wi / 2, yi, f"{wi:.2f}", ha="center", va="center", color="white", fontsize=7)
                left += w
            for yi, n in zip(yy, d["events"], strict=True):
                ax.text(1.01, yi, f"{n:,}", va="center", fontsize=7, color="#555555")
            ax.set_xlim(0, 1)
            ax.set_title(str(pv))
            ax.set_xlabel("Mean gate weight")
            ax.grid(False)
        axes[0][0].set_yticks(range(len(groups)), [str(g) for g in groups])
        axes[0][0].invert_yaxis()
        _legend(fig, axes[0][0])
        fig.tight_layout()
    return fig


def save(fig, name: str, R: A.Results) -> None:
    """Write ``fig`` as ``<name>.png`` and ``<name>.pdf`` in the ``figures`` folder of ``R``."""
    dest = R.root / "figures"
    Path(dest).mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(dest / f"{name}.{ext}", dpi=200, bbox_inches="tight")


COLORS = {label: c for label, c in (*MODELS.values(), *SOURCES.values())} | WINDOW_COLORS


def _interval(d: pl.DataFrame) -> pl.DataFrame:
    """``value``, ``lo``, ``hi`` (95%) from ``mean``, ``se`` or from ``diff``, ``ci_low``, ``ci_high``."""
    if "diff" in d.columns:
        return d.rename({"diff": "value", "ci_low": "lo", "ci_high": "hi"})
    half = 1.96 * pl.col("se")
    return d.with_columns(
        pl.col("mean").alias("value"), (pl.col("mean") - half).alias("lo"), (pl.col("mean") + half).alias("hi")
    )


def _label(col: str, names: dict[str, tuple[str, str]]) -> pl.Expr:
    return pl.col(col).cast(pl.String).replace({k: label for k, (label, _) in names.items()})


# ------------------------------------------------------------------ RQ1: do the histories hold signals?


def hit_curve(R: A.Results, models: list[str]):
    """HR@k for every k (log scale): the share of events (and seeds) with a chosen round in the top k, one panel
    per window, up to the longest list."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(R.windows), figsize=(3.4 * len(R.windows), 2.7), sharey=True, squeeze=False)
        for ax, w in zip(axes[0], R.windows, strict=True):
            for m in models:
                p = R.positions(w, m)
                first = p.group_by("seed", "event_id").agg(pl.col("position").min(), pl.col("n_candidates").first())
                k = np.unique(np.logspace(0, np.log10(first["n_candidates"].max()), 300).round())
                x = np.sort(first["position"].to_numpy())
                label, c = MODELS[m]
                ax.plot(k, np.searchsorted(x, k, side="right") / len(x), color=c, lw=1.5, label=label,
                        ls="--" if m == "random" else "-")  # fmt: skip
            ax.set_xscale("log")
            ax.set_title(w)
            ax.set_xlabel("k (log scale)")
        axes[0][0].set_ylabel("HR@k")
        _legend(fig, axes[0][0])
        fig.tight_layout()
    return fig


def experts_alone(d: pl.DataFrame):
    """:func:`.analysis.experts_alone`: per source, the popularity of the round, the expert with another event's
    history and with its own."""
    names = {
        "g": ("Popularity of the round only", "#999999"),
        "shuffled": ("Expert with another event's history", "#E69F00"),
        "expert": ("Expert with its own history", "#0072B2"),
    }
    d = d.unpivot(index=["source", "window"], on=list(names), variable_name="score", value_name="value")
    d = d.with_columns(_label("source", SOURCES), _label("score", names))
    return bars(d, "source", "score", "window", dict(names.values()), "AUC (0.5 = random order)", base=0.5)


# ------------------------------------------------------------------ RQ2: how much does each source count?


def weights_and_ablations(weights: pl.DataFrame, ablations: pl.DataFrame):
    """The mean weight of each source in the gate next to the AUC each model loses without it."""
    lost = _interval(ablations.filter(pl.col("metric") == "AUC")).with_columns(
        pl.format("AUC lost, {}", _label("model", MODELS)).alias("measure")
    )
    d = pl.concat(
        [
            t.select("window", _label("source", SOURCES), "measure", "value", "lo", "hi")
            for t in (_interval(weights).with_columns(pl.lit("Mean gate weight").alias("measure")), lost)
        ]
    )
    return points(d, "source", "window", "measure", COLORS, "")


# ------------------------------------------------------------------ RQ3: for whom does it change?

EXPERIENCE = "Past rounds of the person"


def weights_by_experience(weights: pl.DataFrame):
    """The mean weight of each source along the history bands."""
    d = _interval(weights).with_columns(_label("source", SOURCES))
    return lines(d, "history_band", "source", "window", COLORS, "Mean gate weight", EXPERIENCE, (0, 1))


def losses_by_experience(ablations: pl.DataFrame, model: str):
    """The AUC ``model`` loses without each source along the history bands."""
    d = _interval(ablations.filter(pl.col("metric") == "AUC", pl.col("model") == model))
    d = d.with_columns(_label("source", SOURCES))
    return lines(d, "history_band", "source", "window", COLORS, f"AUC lost, {MODELS[model][0]}", EXPERIENCE, ref=0.0)


def weights_by_role(weights: pl.DataFrame, source: str):
    """The mean weight of ``source`` along the history bands, one line per role: is it the role, or only a longer
    history?"""
    d = _interval(weights.filter(pl.col("source") == source)).with_columns(_label("role_group", ROLES))
    label = f"Gate weight of the {SOURCES[source][0].lower()}"
    return lines(d, "history_band", "role_group", "window", dict(ROLES.values()), label, EXPERIENCE, (0, 1))


def weights_by_type(weights: pl.DataFrame):
    """The mean weights by investor type, the largest type first."""
    d = weights.pivot("source", index=["window", "investor_type", "events"], values="mean")
    d = d.rename({s: f"w_{s}" for s in A.GATED})
    order = d.group_by("investor_type").agg(pl.col("events").sum().alias("_n"))
    d = d.join(order, on="investor_type").sort(pl.col("_n"), "investor_type", "window", descending=[True, False, False])
    return shares(d, "investor_type", "window")


# ------------------------------------------------------------------ robustness


def by_quarter(R: A.Results, models: list[str]):
    """NDCG@10 of each quarter, one line per model."""
    rows = []
    for w in R.windows:
        for m in models:
            e = V.per_event(R.positions(w, m)).with_columns(pl.col("event_id").str.split("|").list.get(2).alias("q"))
            for (q,), g in sorted(e.group_by("q")):
                mean, se = V.bootstrap_mean(g["NDCG@10"], g["person_id"], R.pipeline)
                rows.append({"window": w, "quarter": q, "model": MODELS[m][0], "mean": mean, "se": se})
    return lines(_interval(pl.DataFrame(rows)), "quarter", "model", "window", COLORS, "NDCG@10", "Quarter")
