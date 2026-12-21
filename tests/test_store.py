from pipeline import store
from pipeline.config import apply_override
from synthetic import make_tables
from test_person_features import PIPELINE


def test_built_once_then_read_back(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "load_tables", lambda p: make_tables())
    tables, events, pf = store.load_common(PIPELINE, tmp_path)
    assert (tmp_path / store.key(PIPELINE) / "config.yaml").exists()

    def no_rebuild(p):
        raise AssertionError("rebuilt instead of read")

    monkeypatch.setattr(store, "load_tables", no_rebuild)
    tables2, events2, pf2 = store.load_common(PIPELINE, tmp_path)
    assert events2.equals(events) and pf2.equals(pf) and events.height > 0
    assert tables2.keys() == tables.keys() and all(tables2[n].equals(tables[n]) for n in tables)
    assert set(make_tables()) <= set(tables)


def test_key_follows_what_the_tables_depend_on():
    k = store.key(PIPELINE)
    assert store.key(apply_override(PIPELINE, {"histories": {"history_years": 2}})) != k
    assert store.key(apply_override(PIPELINE, {"candidates": {"train_sampler": {"n_candidates": 9}}})) == k
