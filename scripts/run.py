"""The pipeline from the command line: the same functions as the notebooks, without the narration.

    uv run python scripts/run.py tables                       # common tables -> data/processed/<key>/
    uv run python scripts/run.py val                          # grids on validation -> results/val/ (best.yaml)
    uv run python scripts/run.py ablations                    # best models without one source -> results/ablations/
    uv run python scripts/run.py all                          # tables, val, ablations
    uv run python scripts/run.py test                         # the test: only at closed configuration
    uv run python scripts/run.py val --models MoE --windows W1
    uv run python scripts/run.py val --quick                  # one-value grids (models.<family>.quick)
    uv run python scripts/run.py val --override features.match.prior=market --out results/variants/market
    uv run python scripts/run.py val --no-wandb               # without Weights & Biases

A variant is the configuration with --override key.sub=value (values read as YAML) or
--override-file file.yaml; its results go to its own --out. Every command also writes what it
prints to log/<command>_<date>_<time>.log. Every model run also goes to Weights & Biases (unless
--no-wandb), in the group of its variant (--variant, by default the name of the --out folder; "main"
for results/); entity and project from .env (see .env.example), wandb login once per machine.

The raw PitchBook files must be in data/pitchbook/ (never versioned) unless data/processed/<key>/
already holds the common tables.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("tables", "val", "ablations", "all", "test")
MODELS = ("random", "LightGBM", "MoE")


class _Tee:
    """Write to the terminal and to the log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> None:
        for s in self.streams:
            s.write(text)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--windows", nargs="+", default=["W1", "W2"], help="windows (the first one chooses the settings)")
    ap.add_argument(
        "--models", nargs="+", default=list(MODELS), choices=MODELS, help="which models to run (default: all)"
    )
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--quick", action="store_true", help="the quick grids, to check that everything runs")
    ap.add_argument(
        "--override",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="configuration variant, e.g. seeds.models=1 models.MoE.grid.l2_theta=[1.0]",
    )
    ap.add_argument("--override-file", help="configuration variant from a YAML file")
    ap.add_argument("--no-log", action="store_true", help="do not write log/<command>_<time>.log")
    ap.add_argument("--no-wandb", action="store_true", help="do not send the model runs to Weights & Biases")
    ap.add_argument("--variant", help="W&B group of the runs (default: the --out folder name, main for results)")
    return ap.parse_args(argv)


def variant_name(args: argparse.Namespace) -> str:
    """``--variant``, else the name of the ``--out`` folder ("main" for the default results/)."""
    if args.variant:
        return args.variant
    name = Path(args.out).resolve().name
    return "main" if name == "results" else name


def run(args: argparse.Namespace) -> None:
    warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked")
    from pipeline import evaluation as V
    from pipeline import experiments as X
    from pipeline import schema, store
    from pipeline.config import apply_override, load_pipeline_config, parse_override

    start = time.time()
    pipeline = load_pipeline_config()
    if args.override_file:
        pipeline = apply_override(pipeline, args.override_file)
    if args.override:
        pipeline = apply_override(pipeline, parse_override(args.override))
    out, windows, models = Path(args.out), tuple(args.windows), tuple(args.models)
    tracker = None
    if not args.no_wandb and args.command != "tables":
        from pipeline.tracking import WandbTracker

        overrides = args.override + ([f"file={args.override_file}"] if args.override_file else [])
        tracker = WandbTracker(pipeline, variant_name(args), overrides, origin="cli")

    tables, events, person_features = store.load_common(pipeline)  # read from data/processed/, built the first time
    print(f"[{time.time() - start:7.0f} s] common tables: {store.PROCESSED_DIR / store.key(pipeline)}", flush=True)
    if args.command == "tables":
        for name in schema.SCHEMA:
            print(f"  {name:15} {tables[name].height:>10,} rows")
        print(f"  {'events':15} {events.height:>10,} rows")
        return
    tables = {n: t for n, t in tables.items() if n in schema.SCHEMA}
    data = V.build_choice_data(events, tables, pipeline, person_features)
    print(f"[{time.time() - start:7.0f} s] data ready", flush=True)
    if args.command in ("val", "all"):
        X.run_validation(data, pipeline, windows, out, models, args.quick, tracker)
    if args.command in ("ablations", "all"):
        X.run_ablations(data, pipeline, X.load_best(out), windows, out, models, tracker)
    if args.command == "test":
        X.run_test(data, tables, pipeline, X.load_best(out), windows, out, models, tracker)
    print(f"[{time.time() - start:7.0f} s] done", flush=True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.no_log:
        run(args)
        return
    (ROOT / "log").mkdir(exist_ok=True)
    path = ROOT / "log" / f"{args.command}_{datetime.now():%Y%m%d_%H%M%S}.log"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"$ {' '.join(sys.argv)}\n")
        sys.stdout, sys.stderr = _Tee(sys.__stdout__, f), _Tee(sys.__stderr__, f)
        try:
            run(args)
        except BaseException:
            traceback.print_exc()
            raise SystemExit(1) from None
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    print(f"log: {path}")


if __name__ == "__main__":
    main()
