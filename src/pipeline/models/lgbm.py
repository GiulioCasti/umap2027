"""LightGBM LambdaRank: the tabular reference ("ceiling") model.

Every candidate is a row with the match columns of the active sources (step 6; the market columns
when the market is active), the candidate's own attributes (:mod:`pipeline.features.candidate`, the
same values the transformers read as cells: ``cand_*``), ``prior_network`` and ``prior_org`` (how many of
the usual co-investors of the person, and of the person's org at the cut, already invested in the candidate's
company; each not there without its source) and the
event's features (:func:`pipeline.features.event.event_features`, without ``n_past_rounds``: the same
rounds as ``n_person``; the history sizes of the active sources only). One query group per event, label = chosen. It learns from the
training candidates of ``candidates.train_sampler`` (499 uniform negatives), a quarter at
a time, and has no early stopping: ``n_estimators`` and the other settings are chosen on
the validation set like any other setting, so the validated and the tested model are
built the same way. ``val`` is not used.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl

from pipeline.config import apply_override
from pipeline.features.candidate import PRIORS, round_cells
from pipeline.features.event import (
    EVENT_CATEGORICAL,
    EVENT_NUMERIC,
    category_frequencies,
    event_features,
    frequency_encoded,
)
from pipeline.features.match import match_features
from pipeline.histories import SOURCES
from pipeline.models.base import ChoiceData

#: The candidate's own attributes, as columns ``cand_<name>``.
CANDIDATE_CATEGORICAL = ("sector", "stage", "country", "path")
CANDIDATE_NUMERIC = ("amount", "company_age", "team_size", "stage_rank")
CATEGORICAL = [*EVENT_CATEGORICAL, *[f"cand_{c}" for c in CANDIDATE_CATEGORICAL]]


class LambdaRank:
    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_data_in_leaf: int = 50,
        seed: int = 0,
        name: str = "LightGBM",
        encoding: str = "native",
    ):
        if encoding not in ("native", "frequency"):
            raise ValueError(f"encoding must be native or frequency, got {encoding!r}")
        self.n_estimators, self.name, self.encoding = n_estimators, name, encoding
        self.frequencies: dict[str, dict[str, float]] = {}
        self.params = {
            "objective": "lambdarank",
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_data_in_leaf": min_data_in_leaf,
            "seed": seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
        self.active: tuple[str, ...] = SOURCES
        self.feature_names: list[str] = []
        self.categories: dict[str, list[str]] = {}
        self.booster: lgb.Booster | None = None

    def _frame(self, data: ChoiceData) -> pl.DataFrame:
        """The features of ``data.candidates`` (one quarter), sorted by event and round."""
        with_history = [s for s in data.pipeline["features"]["match"]["sources"] if s in self.active]
        p = apply_override(data.pipeline, {"features": {"match": {"sources": with_history}}})
        f = match_features(data.candidates.select("event_id", "round_id"), data.events, data.tables, p, data.histories)
        if "market" not in self.active:
            f = f.drop(pl.selectors.starts_with("match_market_"))
        # n_past_rounds: the same rounds as n_person, which every model reads
        drop = ["n_past_rounds", *[f"n_{s}" for s in ("person", "org", "network") if s not in self.active]]
        ev = event_features(data).drop(drop)
        ev = ev.with_columns(pl.col([c for c in EVENT_NUMERIC if c in ev.columns]).cast(pl.Float32))
        cells = round_cells(data.tables, data.pipeline).select(
            "round_id",
            *[pl.col(c).alias(f"cand_{c}") for c in CANDIDATE_CATEGORICAL],
            *[pl.col(c).cast(pl.Float32).alias(f"cand_{c}") for c in CANDIDATE_NUMERIC],
        )
        f = f.join(ev, on="event_id", how="left").join(cells, on="round_id", how="left")
        c = data.candidates.select("event_id", "round_id").join(
            data.events.select("event_id", "cut"), on="event_id", maintain_order="left"
        )
        for s, count in PRIORS.items():
            if s in self.active:
                prior = pl.Series(f"prior_{s}", count(c, data.tables, data.histories), dtype=pl.Float32)
                f = f.join(c.select("event_id", "round_id", prior), on=["event_id", "round_id"], how="left")
        return f.sort("event_id", "round_id")

    def _native(self) -> list[str]:
        """The categorical columns read as LightGBM categories (the event's only by share with ``frequency``)."""
        return CATEGORICAL if self.encoding == "native" else CATEGORICAL[len(EVENT_CATEGORICAL) :]

    def _matrix(self, df: pl.DataFrame) -> np.ndarray:
        """``feature_names`` as float32; categories as codes of the training vocabulary, unseen or null -> missing
        (``native``); with ``frequency`` the event's categories as their training share (unseen -> 0)."""
        if self.encoding == "frequency":
            df = df.with_columns(frequency_encoded(c, self.frequencies) for c in EVENT_CATEGORICAL)
        cats = [
            pl.col(c).replace_strict(self.categories[c], list(range(len(self.categories[c]))), default=None,
                                     return_dtype=pl.Int32).alias(c)
            for c in self._native()
        ]  # fmt: skip
        return df.with_columns(cats).select(pl.col(self.feature_names).cast(pl.Float32)).to_numpy()

    def fit(self, train: ChoiceData, val: ChoiceData | None, active_sources: tuple[str, ...] = SOURCES) -> None:
        self.active = tuple(active_sources)
        # Every event lives in one quarter and each part is sorted by event: the rows of an event are
        # contiguous without a global sort. The categories' vocabulary needs all parts, so one pass
        # keeps the frames (float32) and a second turns each into its matrix, dropping it.
        parts = [
            self._frame(b).join(b.candidates.select("event_id", "round_id", "is_chosen"), on=["event_id", "round_id"])
            for b in train.sampled_batches()
        ]
        if not parts:
            raise ValueError("LambdaRank: no training events")
        self.categories = {
            c: sorted(pl.concat([p[c].drop_nulls().unique() for p in parts]).unique().to_list()) for c in CATEGORICAL
        }
        self.frequencies = category_frequencies(
            pl.concat([p.unique("event_id").select(EVENT_CATEGORICAL) for p in parts])
        )
        self.feature_names = (
            [c for c in parts[0].columns if c.startswith("match_")]
            + [c for c in EVENT_NUMERIC if c in parts[0].columns]
            + [f"cand_{c}" for c in CANDIDATE_NUMERIC]
            + [f"prior_{s}" for s in PRIORS if f"prior_{s}" in parts[0].columns]
            + CATEGORICAL
        )
        X, label, group = [], [], []
        while parts:
            p = parts.pop(0)
            X.append(self._matrix(p))
            label.append(p["is_chosen"].cast(pl.Int32).to_numpy())
            group.append(p.group_by("event_id", maintain_order=True).len()["len"].to_numpy())
        ds = lgb.Dataset(
            np.vstack(X),
            label=np.concatenate(label),
            group=np.concatenate(group),
            feature_name=self.feature_names,
            categorical_feature=self._native(),
        )
        del X
        self.booster = lgb.train(self.params, ds, num_boost_round=self.n_estimators)

    def score(self, data: ChoiceData) -> pl.DataFrame:
        df = self._frame(data)
        return df.select("event_id", "round_id").with_columns(
            pl.Series("score", self.booster.predict(self._matrix(df)))
        )

    def importance_by_source(self) -> dict[str, float]:
        """Total gain of the features of each source (``match_<source>_*``, ``n_<source>``, ``prior_<source>``: the
        network's and the org's), of the candidate alone (``cand_*``); the rest is ``event``."""
        out: dict[str, float] = {}
        for name, gain in zip(self.feature_names, self.booster.feature_importance("gain"), strict=True):
            source = next((s for s in SOURCES if name.startswith((f"match_{s}_", f"n_{s}", f"prior_{s}"))), None)
            source = source or ("candidate" if name.startswith("cand_") else "event")
            out[source] = out.get(source, 0.0) + float(gain)
        return out
