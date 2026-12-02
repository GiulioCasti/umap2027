import polars as pl
import pytest

from synthetic import RANDOM_PIPELINE

pytest.importorskip("wandb")
from pipeline.tracking import WandbTracker  # noqa: E402


def test_log_run_without_network():
    tracker = WandbTracker(RANDOM_PIPELINE, "test", ["seeds.models=1"], mode="disabled")
    assert tracker.common["variant"] == "test" and tracker.common["overrides"] == ["seeds.models=1"]
    table = pl.DataFrame({"source": ["person"], "theta": [0.5]})
    tracker.log_run(
        "val", "W1", "MoE l2_theta=1", {"l2_theta": 1.0}, {"MRR mean": 0.1}, RANDOM_PIPELINE, {"theta": table}
    )
