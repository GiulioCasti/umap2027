"""Step 6 (optional): what a model may know about the event's person, one row per event.

The sizes of the person, org and network histories (:meth:`pipeline.histories.Histories.sizes`)
and the person's features at the cut (:mod:`pipeline.person_features`): all dated before ``cut``.
Missing values stay missing (null); a model decides how to read them.
"""

from __future__ import annotations

import polars as pl

from pipeline.models.base import ChoiceData

EVENT_NUMERIC = [
    "n_person",
    "n_org",
    "n_network",
    "n_past_rounds",
    "years_since_last",
    "org_size",
    "org_median_round_amount",
]
EVENT_CATEGORICAL = ["investor_type", "role_group"]


def event_features(data: ChoiceData) -> pl.DataFrame:
    """``event_id``, :data:`EVENT_NUMERIC`, :data:`EVENT_CATEGORICAL` for every event of ``data``."""
    sizes = data.histories.sizes(data.events["event_id"]).drop("n_market")
    person = data.person_features.select(
        "event_id", *[c for c in EVENT_NUMERIC + EVENT_CATEGORICAL if c in data.person_features.columns]
    )
    return (
        data.events.select("event_id")
        .join(sizes, on="event_id", how="left")
        .join(person, on="event_id", how="left")
        .select("event_id", *EVENT_NUMERIC, *EVENT_CATEGORICAL)
    )


def category_frequencies(ev: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Share of each value of :data:`EVENT_CATEGORICAL` among the events (rows) of ``ev``; null is a value ("null").
    Computed on the training events, it is the frequency encoding of the categories."""
    return {c: dict(ev[c].fill_null("null").value_counts(normalize=True).iter_rows()) for c in EVENT_CATEGORICAL}


def frequency_encoded(c: str, frequencies: dict[str, dict[str, float]]) -> pl.Expr:
    """Column ``c`` as the training share of its value (0 for a value never seen in training)."""
    return pl.col(c).fill_null("null").replace_strict(frequencies[c], default=0.0, return_dtype=pl.Float64).alias(c)
