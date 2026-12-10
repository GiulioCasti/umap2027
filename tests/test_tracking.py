from pipeline import evaluation as V
from pipeline import events as E
from pipeline.models.moe import MoE
from pipeline.tracking import WandbTracker, metrics, moe_tables
from synthetic import RANDOM_PIPELINE, make_random_tables


def test_metrics_and_moe_tables():
    t = make_random_tables()
    d = V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)
    m = MoE()
    pos = V.validate(m, d, "W1")
    values = metrics(pos, RANDOM_PIPELINE, "x/")
    assert (
        values["x/events"] == pos["event_id"].n_unique()
        and values["x/chosen_rounds"] == pos.height
        and {"x/MRR mean", "x/MRR se", "x/HR@10 mean"} <= set(values)
    )
    tables = moe_tables(m, d[("W1", "val")])
    assert set(tables) == {"theta", "gate_by_investor_type"}
    assert tables["gate_by_investor_type"]["events"].sum() == d[("W1", "val")].events.height
    assert moe_tables(object(), d[("W1", "val")]) == {}

    tracker = WandbTracker(RANDOM_PIPELINE, "test", ["seeds.models=[1]"], origin="notebook", mode="disabled")
    assert tracker.common["origin"] == "notebook" and tracker.common["overrides"] == ["seeds.models=[1]"]
    tracker.log_run("val", "W1", "MoE", {"l2_theta": 1.0}, pos, RANDOM_PIPELINE, m, d[("W1", "val")], {"seconds": 1.0})
    run = tracker.start("val", "W1", "random", None, RANDOM_PIPELINE, seed=1)  # one W&B run per seed
    assert run.config["seed"] == 1 and run.name.endswith("seed=1")
    run.finish()
    run = tracker.start("val", "W1", "random", None, RANDOM_PIPELINE)  # the default of make_model
    assert run.config["seed"] == RANDOM_PIPELINE["seeds"]["models"][0]
    run.finish()
