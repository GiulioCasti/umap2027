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
