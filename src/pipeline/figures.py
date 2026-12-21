"""Figures of the results, read from ``results/<stage>/`` only (positions, gate weights, ``alone``, summary).

Three drawing functions cover every figure: :func:`points` (a value with its 95% interval per row: paired
differences, ablations, metrics by group), :func:`lines` (a value along ordered categories: history bands,
quarters) and :func:`shares` (the gate's weights as 100% bars). :func:`hit_curve` draws HR@k for every k.
:func:`make_all` computes the tables from the runs present and writes each figure they allow as PNG and PDF;
the ablation and gate figures appear once those runs are there. The paired comparisons drawn are also written
in ``tests.csv``, with their p-values (:func:`tests_table`). Labels are in English, for the paper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from pipeline import evaluation as V
from pipeline import experiments as X

#: Model name in ``summary.csv`` → (label, colour); colours from the Okabe–Ito palette (colour-blind safe), fixed
#: per model in every figure.
MODELS = {
    "random": ("Random", "#999999"),
    "LightGBM": ("LightGBM", "#E69F00"),
    "AttentionMoE": ("Attention MoE", "#0072B2"),
    "Attention": ("Single-context transformer", "#CC79A7"),
    "AttentionMoE split": ("Attention MoE split by angel", "#56B4E9"),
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


def lines(df: pl.DataFrame, x: str, hue: str, panel: str, colors: dict, ylabel: str, xlabel: str, ylim=None):
    """``value`` along the categories of ``x`` (in order of appearance, per panel), one line per ``hue`` with its interval
    ``lo``–``hi`` as a band, one panel per ``panel``; ``ylim`` fixes the y axis (default: fitted to the data)."""
    with plt.rc_context(STYLE):
        panels, hues = (df[c].unique(maintain_order=True).to_list() for c in (panel, hue))
        fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 2.6), sharey=True, squeeze=False)
        for ax, pv in zip(axes[0], panels, strict=True):
            xs = df.filter(pl.col(panel) == pv)[x].unique(maintain_order=True).to_list()  # each panel its own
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


def hit_curve(pos: dict[str, dict[str, pl.DataFrame]]):
    """HR@k for every k (log scale): the share of events (and seeds) with a chosen round in the top k, one panel
    per window ``pos[window][model]``, up to the longest list."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(pos), figsize=(3.4 * len(pos), 2.7), sharey=True, squeeze=False)
        for ax, (w, models) in zip(axes[0], pos.items(), strict=True):
            for m, p in models.items():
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


# ------------------------------------------------------------------ tables from results/


def _ci(d: pl.DataFrame) -> pl.DataFrame:
    """``diff``, ``ci_low``, ``ci_high`` (:func:`.evaluation.compare`) as ``value``, ``lo``, ``hi``."""
    return d.rename({"diff": "value", "ci_low": "lo", "ci_high": "hi"})


#: The metrics of the paired comparisons drawn and tested.
TESTED = ("NDCG@10", "AUC")


def tests_table(parts: list[pl.DataFrame]) -> pl.DataFrame:
    """The paired comparisons of ``parts`` (:func:`_ci`, with ``family``, ``comparison``, ``window`` and, within
    groups, ``group``) on :data:`TESTED`, with ``p_holm``: the Holm correction over the comparisons of the same
    ``family`` and ``metric``, both windows together."""
    d = pl.concat(parts, how="diagonal_relaxed").filter(pl.col("metric").is_in(TESTED))
    if "group" not in d.columns:
        d = d.with_columns(pl.lit(None, pl.String).alias("group"))
    d = V.holm(d.rename({"value": "diff", "lo": "ci_low", "hi": "ci_high"}), ["family", "metric"])
    return d.select("family", "metric", "window", "comparison", "group", "diff", "ci_low", "ci_high", "p_value",
                    "p_holm").sort("family", "metric", "window", maintain_order=True)  # fmt: skip


def _mean_se(d: pl.DataFrame) -> pl.DataFrame:
    """``mean``, ``se`` as ``value``, ``lo``, ``hi`` (95%)."""
    return d.with_columns(
        pl.col("mean").alias("value"), (pl.col("mean") - 1.96 * pl.col("se")).alias("lo"),
        (pl.col("mean") + 1.96 * pl.col("se")).alias("hi"),
    )  # fmt: skip


def _per_event(root: Path, window: str, model: str, file: str) -> pl.DataFrame | None:
    """The ``file`` (weights, alone) of every seed of a run, or None."""
    paths = sorted((root / window).glob(f"{X.folder(model, '*')}/{file}"))
    return pl.concat([pl.read_parquet(p) for p in paths]) if paths else None


def make_all(out: Path | str, stage: str, pipeline: dict[str, Any], event_groups: pl.DataFrame) -> list[Path]:
    """Every figure the runs in ``<out>/<stage>/`` allow, in ``<out>/<stage>/figures/`` (PNG and PDF), and there
    ``tests.csv``, the paired comparisons with their p-values (:func:`tests_table`);
    ``event_groups``: :func:`.evaluation.groups`. Returns the files written."""
    root = Path(out) / stage
    dest = root / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    runs = pl.read_csv(root / "summary.csv", infer_schema_length=None)
    min_events = pipeline["evaluation"]["min_group_events"]
    windows = sorted(runs["window"].unique().to_list())
    pos = {(w, m): X.load_positions(out, stage, w, m) for w, m in runs.select("window", "model").unique().iter_rows()}
    base = [m for m in MODELS if all((w, m) in pos for w in windows)]
    models = [m for m in base if m != "random"]
    colors = {label: c for label, c in MODELS.values()} | {label: c for label, c in SOURCES.values()} | WINDOW_COLORS
    written: list[Path] = []
    tests: list[pl.DataFrame] = []

    def save(fig, name: str) -> None:
        for ext in ("png", "pdf"):
            fig.savefig(dest / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(dest / f"{name}.png")

    save(hit_curve({w: {m: pos[(w, m)] for m in base} for w in windows}), "01_hit_curve")
    ndcg = [
        _mean_se(V.metrics(pos[(w, m)], pipeline).filter(pl.col("metric").str.starts_with("NDCG@"))).with_columns(
            pl.col("metric").str.strip_prefix("NDCG@").alias("k"), pl.lit(MODELS[m][0]).alias("model"),
            pl.lit(w).alias("window"),
        )
        for w in windows
        for m in base
    ]  # fmt: skip
    save(lines(pl.concat(ndcg), "k", "model", "window", colors, "NDCG@k", "k"), "01b_ndcg_at_k")

    pairs = [("Attention", "AttentionMoE"), ("AttentionMoE", "LightGBM"), ("Attention", "LightGBM"),
             ("AttentionMoE split", "AttentionMoE")]  # fmt: skip
    pairs = [(a, b) for a, b in pairs if a in base and b in base]
    rows = [
        _ci(V.compare(pos[(w, a)], pos[(w, b)], pipeline)).with_columns(
            pl.lit(f"{MODELS[a][0]} − {MODELS[b][0]}").alias("comparison"), pl.lit(w).alias("window")
        )
        for w in windows
        for a, b in pairs
    ]
    if rows:
        d = pl.concat(rows).filter(pl.col("metric").is_in(TESTED))
        split = pl.col("comparison").str.starts_with(MODELS["AttentionMoE split"][0])  # the robustness check
        tests.append(d.with_columns(pl.when(split).then(pl.lit("split")).otherwise(pl.lit("models")).alias("family")))
        save(points(d, "comparison", "window", "metric", colors, "Paired difference (95% CI)"), "02_model_differences")

    # ablations: what is lost without each source (full − without), and the gate's weights next to it
    drops = [
        _ci(V.compare(pos[(w, f)], pos[(w, f"{f} without {s}")], pipeline)).with_columns(
            pl.lit(SOURCES[s][0]).alias("source"), pl.lit(MODELS[f][0]).alias("model"), pl.lit(w).alias("window")
        )
        for w in windows
        for f in ("LightGBM", "AttentionMoE")
        for s in SOURCES
        if (w, f) in pos and (w, f"{f} without {s}") in pos
    ]
    drops = pl.concat(drops) if drops else None
    if drops is not None:
        tests.append(
            drops.with_columns(
                pl.format("ablations, {}", "model").alias("family"),
                pl.format("full − without {}", pl.col("source").str.to_lowercase()).alias("comparison"),
            ).drop("source", "model")
        )
        for metric in TESTED:
            d = drops.filter(pl.col("metric") == metric)
            save(points(d, "source", "model", "window", colors, f"Loss without the source, {metric}"),
                 f"03_ablations_{metric.replace('@', '')}")  # fmt: skip

    type_order = (
        event_groups.unique("event_id").group_by("investor_type").len().sort("len", descending=True)["investor_type"]
    )
    type_rank = {g: i for i, g in enumerate(type_order)}  # the investor types from the largest, in every figure
    ev = event_groups.unique("event_id").select(
        "event_id", "investor_type", "history_band", "angel_at_cut", "role_group"
    )
    role_label = pl.col("role_group").cast(pl.String).replace({r: label for r, (label, _) in ROLES.items()})
    weights = {w: _per_event(root, w, "AttentionMoE", "weights.parquet") for w in windows}
    if all(x is not None for x in weights.values()):
        wcols = [f"w_{s}" for s in ("person", "org", "network")]
        per_event = {
            w: x.group_by("event_id", "person_id").agg(pl.col(wcols).mean()).join(ev, on="event_id")
            for w, x in weights.items()
        }
        by_type = pl.concat(
            [
                e.group_by("investor_type").agg(pl.len().alias("events"), pl.col(wcols).mean())
                .filter(pl.col("events") >= min_events).sort(pl.col("investor_type").replace_strict(type_rank))
                .with_columns(pl.lit(w).alias("window"))
                for w, e in per_event.items()
            ]
        )  # fmt: skip
        save(shares(by_type, "investor_type", "window"), "04_gate_by_investor_type")
        by_role = pl.concat(
            [
                e.group_by("role_group").agg(pl.len().alias("events"), pl.col(wcols).mean())
                .filter(pl.col("events") >= min_events).sort("role_group")
                .with_columns(role_label, pl.lit(w).alias("window"))
                for w, e in per_event.items()
            ]
        )  # fmt: skip
        save(shares(by_role, "role_group", "window"), "14_gate_by_role")
        # the role within the same history band, among the VCs: is it the role or only a longer history?
        # one figure per weight, all on the same 0-1 axis so that their heights compare
        for s in ("person", "org", "network"):
            vc = []
            for w, e in per_event.items():
                e = e.filter(pl.col("investor_type") == "Venture Capital")
                for b in e["history_band"].unique().sort().to_list():  # the bands in their order
                    for r in ROLES:
                        g = e.filter((pl.col("history_band") == b) & (pl.col("role_group") == r))
                        if g.height >= min_events:
                            m, se = V.bootstrap_mean(g[f"w_{s}"], g["person_id"], pipeline)
                            vc.append({"window": w, "history_band": b, "role": ROLES[r][0], "value": m,
                                       "lo": m - 1.96 * se, "hi": m + 1.96 * se})  # fmt: skip
            if vc:
                save(lines(pl.DataFrame(vc), "history_band", "role", "window", {v[0]: v[1] for v in ROLES.values()},
                           f"Gate weight of the {SOURCES[s][0].lower()} (VC)", "Past rounds of the person", (0, 1)),
                     f"16_{s}_weight_by_role_and_history_vc")  # fmt: skip
        band = []
        for w, e in per_event.items():
            for b in e["history_band"].unique().sort().to_list():  # the bands in their order
                g = e.filter(pl.col("history_band") == b)
                for s in ("person", "org", "network"):
                    m, se = V.bootstrap_mean(g[f"w_{s}"], g["person_id"], pipeline)
                    band.append({"window": w, "history_band": b, "source": SOURCES[s][0], "value": m,
                                 "lo": m - 1.96 * se, "hi": m + 1.96 * se})  # fmt: skip
        band = pl.DataFrame(band)
        save(lines(band, "history_band", "source", "window", colors, "Mean gate weight", "Past rounds of the person",
                   (0, 1)), "05_gate_by_history_band")  # fmt: skip
        if drops is not None:
            mean_w = pl.concat(
                [
                    e.select(pl.col(wcols).mean().cast(pl.Float64)).unpivot(variable_name="source", value_name="value")
                    .with_columns(pl.lit(w).alias("window"))
                    for w, e in per_event.items()
                ]
            ).with_columns(
                pl.col("source").str.strip_prefix("w_").replace({s: SOURCES[s][0] for s in SOURCES}),
                pl.lit("Mean gate weight").alias("measure"), pl.col("value").alias("lo"), pl.col("value").alias("hi"),
            )  # fmt: skip
            loss = (
                drops.filter((pl.col("model") == MODELS["AttentionMoE"][0]) & (pl.col("metric") == "AUC"))
                .select("source", "value", "lo", "hi", "window")
                .with_columns(pl.lit("AUC lost without it").alias("measure"))
            )
            d = pl.concat([mean_w.select(loss.columns), loss])
            save(points(d, "source", "window", "measure", colors, "Attention MoE", ref=0.0), "06_weights_and_ablations")

    def placebo(w: str) -> pl.DataFrame:
        """The AUC of each expert with its source's histories shuffled (null when the run has none)."""
        x = _per_event(root, w, "AttentionMoE", "placebo.parquet")
        if x is None:
            return pl.DataFrame(schema={"source": pl.String, "shuffled": pl.Float64})
        return x.group_by("source").agg(pl.col("shuffled").mean().cast(pl.Float64))

    alone = [
        x.group_by("source")
        .agg(pl.col("g", "expert").mean().cast(pl.Float64))
        .join(placebo(w), on="source", how="left")
        .sort(pl.col("source").replace_strict({s: i for i, s in enumerate(SOURCES)}))
        .with_columns(pl.lit(w).alias("window"))
        for w in windows
        if (x := _per_event(root, w, "AttentionMoE", "alone.parquet")) is not None
    ]
    if alone:
        names = {
            "g": "Popularity of the round only",
            "shuffled": "Expert with another event's history",
            "expert": "Expert with its own history",
        }
        d = (
            pl.concat(alone)
            .unpivot(index=["source", "window"], on=list(names), variable_name="score", value_name="value")
            .drop_nulls("value")
            .with_columns(
                pl.col("source").replace({s: SOURCES[s][0] for s in SOURCES}),
                pl.col("score").replace(names),
                pl.col("value").alias("lo"), pl.col("value").alias("hi"),
            )
        )  # fmt: skip
        alone_colors = dict(zip(names.values(), ("#999999", "#E69F00", "#0072B2"), strict=True))
        save(bars(d, "source", "score", "window", alone_colors, "AUC (0.5 = random order)", base=0.5),
             "07_experts_alone")  # fmt: skip

    for by, fname in (("investor_type", "08"), ("history_band", "09"), ("role_group", "15")):
        rows = []
        for w in windows:
            for m in models:
                t = V.metrics_by_group(pos[(w, m)], event_groups, by, pipeline)
                rows.append(_mean_se(t).with_columns(pl.lit(MODELS[m][0]).alias("model"), pl.lit(w).alias("window")))
        d = pl.concat(rows).filter(pl.col("events") >= min_events)
        for metric in ("AUC", "NDCG@10"):
            dm = d.filter(pl.col("metric") == metric)
            if by == "investor_type":
                dm = dm.sort(pl.col(by).replace_strict(type_rank), maintain_order=True)
                fig = points(dm, by, "model", "window", colors, f"{metric} (95% CI)", ref=None)
            elif by == "role_group":
                fig = points(dm.with_columns(role_label), by, "model", "window", colors, f"{metric} (95% CI)", ref=None)
            else:
                fig = lines(dm, by, "model", "window", colors, metric, "Past rounds of the person")
            save(fig, f"{fname}_{metric.replace('@', '')}_by_{by}")

    diffs = []
    for w in windows:
        for a, b in [p for p in pairs if p[0] != "AttentionMoE split"]:
            t = _ci(V.compare_by_group(pos[(w, a)], pos[(w, b)], event_groups, "investor_type", pipeline))
            diffs.append(t.with_columns(pl.lit(f"{MODELS[a][0]} − {MODELS[b][0]}").alias("comparison"),
                                        pl.lit(w).alias("window")))  # fmt: skip
    if diffs:
        d = pl.concat(diffs).filter(pl.col("events") >= min_events)
        d = d.sort(pl.col("investor_type").replace_strict(type_rank), maintain_order=True)
        by_type = d.with_columns(pl.format("{}, by investor type", "comparison").alias("family"))
        tests.append(by_type.rename({"investor_type": "group"}))
        cmp_colors = dict(
            zip(d["comparison"].unique(maintain_order=True), ("#CC79A7", "#0072B2", "#009E73"), strict=False)
        )
        for metric in ("AUC", "NDCG@10"):
            save(points(d.filter(pl.col("metric") == metric), "investor_type", "comparison", "window", cmp_colors,
                        f"Paired difference in {metric} (95% CI)"), f"10_differences_{metric.replace('@', '')}_by_investor_type")  # fmt: skip

    if "AttentionMoE split" in base:
        rows = [
            _ci(V.compare_by_group(pos[(w, "AttentionMoE split")], pos[(w, "AttentionMoE")], event_groups,
                                   "angel_at_cut", pipeline)).with_columns(pl.lit(w).alias("window"))
            for w in windows
        ]  # fmt: skip
        d = (
            pl.concat(rows)
            .filter(pl.col("metric").is_in(TESTED))
            .with_columns(pl.col("angel_at_cut").replace_strict({True: "Angels", False: "With a fund"}).alias("group"))
        )
        save(points(d, "group", "window", "metric", colors, "Split − single model (95% CI)"), "11_split_by_angel")
        family, comparison = "split, by angel", f"{MODELS['AttentionMoE split'][0]} − {MODELS['AttentionMoE'][0]}"
        tests.append(d.with_columns(pl.lit(family).alias("family"), pl.lit(comparison).alias("comparison")))

    if tests:
        tests_table(tests).write_csv(dest / "tests.csv")

    rows = []
    for w in windows:
        for m in models:
            e = V.per_event(pos[(w, m)]).with_columns(pl.col("event_id").str.split("|").list.get(2).alias("quarter"))
            for (q,), g in sorted(e.group_by("quarter")):
                mean, se = V.bootstrap_mean(g["NDCG@10"], g["person_id"], pipeline)
                rows.append({"window": w, "quarter": q, "model": MODELS[m][0], "value": mean,
                             "lo": mean - 1.96 * se, "hi": mean + 1.96 * se})  # fmt: skip
    save(lines(pl.DataFrame(rows), "quarter", "model", "window", colors, "NDCG@10", "Quarter"), "12_ndcg10_by_quarter")

    if runs["seed"].n_unique() < 2:  # the spread over seeds needs more than one
        return written
    s = runs.filter(pl.col("model").is_in(models)).select(
        "window", pl.col("model").replace_strict({m: MODELS[m][0] for m in models}), pl.col("NDCG@10 mean").alias("v")
    )
    d = s.group_by("window", "model").agg(
        pl.col("v").mean().alias("value"), pl.col("v").min().alias("lo"), pl.col("v").max().alias("hi")
    )
    d = d.sort("window", pl.col("model").replace_strict({MODELS[m][0]: i for i, m in enumerate(models)}))
    d = d.with_columns(pl.lit("NDCG@10 over the seeds").alias("panel"))
    save(points(d, "model", "window", "panel", colors, "NDCG@10: mean, min and max over the seeds", ref=None),
         "13_seed_spread")  # fmt: skip
    return written
