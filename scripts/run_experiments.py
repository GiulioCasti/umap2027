"""Run the experiments of every model (validation, ablations, test) without a notebook.

    uv run python scripts/run_experiments.py --stage val            # grids on validation -> results/best.yaml
    uv run python scripts/run_experiments.py --stage ablations      # reads results/best.yaml
    uv run python scripts/run_experiments.py --stage all            # val, then ablations
    uv run python scripts/run_experiments.py --stage all --test     # ... and the test (closed configuration only)
    uv run python scripts/run_experiments.py --stage val --models MoE   # only the MoE (best.yaml keeps LightGBM's)

The raw PitchBook files must be in data/pitchbook/ (not versioned). Outputs in --out (default results/).
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import yaml


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("val", "ablations", "all", "none"), default="all",
                    help="val = grids on validation; ablations = best models without one source; all = both; none = only --test")
    ap.add_argument("--test", action="store_true", help="also run the test (only at closed configuration)")
    ap.add_argument("--windows", nargs="+", default=["W1", "W2"], help="windows (the first one chooses the settings)")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--quick", action="store_true", help="one-value grids, to check that everything runs")
    ap.add_argument("--models", nargs="+", default=["random", "NB", "LightGBM", "MoE"],
                    choices=["random", "NB", "LightGBM", "MoE"], help="which models to run (default: all)")
    args = ap.parse_args(argv)

    warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked")
    from pipeline import evaluation as V
    from pipeline import experiments as X
    from pipeline import schema
    from pipeline import store
    from pipeline.config import load_pipeline_config

    start = time.time()
    grids = {**X.DEFAULT_GRIDS, **({"lgbm_trees": (200,), "lgbm_leaves": (31,), "moe_l2_theta": (1.0,)} if args.quick else {})}
    out, windows, models = Path(args.out), tuple(args.windows), tuple(args.models)
    pipeline = load_pipeline_config()
    tables, events, person_features = store.load_common(pipeline)   # from data/processed/, built the first time
    tables = {n: t for n, t in tables.items() if n in schema.SCHEMA}
    data = V.build_choice_data(events, tables, pipeline, person_features)
    print(f"[{time.time() - start:7.0f} s] data ready", flush=True)

    best = None
    if args.stage in ("val", "all"):
        _, best = X.run_validation(data, pipeline, grids, windows, out, models)
    if args.stage in ("ablations", "all") or args.test:
        if best is None:
            path = out / "best.yaml"
            if not path.exists():
                sys.exit(f"{path} not found: run --stage val first")
            best = yaml.safe_load(path.read_text())
    if args.stage in ("ablations", "all"):
        X.run_ablations(data, pipeline, best, grids, windows, out, models)
    if args.test:
        X.run_test(data, tables, pipeline, best, grids, windows, out, models)
    print(f"[{time.time() - start:7.0f} s] done", flush=True)


if __name__ == "__main__":
    main()
