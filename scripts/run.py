"""The pipeline from the command line: the same functions as the notebooks, without the narration.

    uv run python scripts/run.py tables                         # common tables -> data/processed/<key>/
    uv run python scripts/run.py experiments                    # W&B sweep: every block of sweeps.experiments.blocks (one per
                                                                #   research question), every window -> results/val/
    uv run python scripts/run.py experiments --block rq1 rq2    # only these blocks
    uv run python scripts/run.py experiments --model random LightGBM   # only these models (here: no GPU needed)
    uv run python scripts/run.py experiments --stage test       # the same on the test (closed configuration only)
    uv run python scripts/run.py experiments --stage test_train_only   # the test without the refit on the validation year
    uv run python scripts/run.py search --model LightGBM        # W&B sweep: Bayesian hyperparameter search on one window
    uv run python scripts/run.py cap                            # how many rounds of a history to read (sweeps.cap):
                                                                #   -> results/cap/<cap>/, prints the cap chosen
    uv run python scripts/run.py experiments --sweep-id ID      # another machine joins the same sweep
    uv run python scripts/run.py experiments --no-wandb         # the same runs, locally, one after the other
    uv run python scripts/run.py search --model LightGBM --no-wandb   # the same Bayesian search, nothing logged online
    uv run python scripts/run.py experiments --override "seeds.models=[0]"   # one seed only (quick)

The lists of runs are in experiments.py, the windows, the search window and method in the sweeps
section of config/pipeline.yaml; every experiment once per seed of seeds.models, every point of a search
once with the seed seeds.search (a Bayesian W&B sweep over models.<family>.space, at most
sweeps.search.runs points; with --no-wandb W&B's same algorithm runs on this machine, without the server
and nothing logged online). Every W&B run is one model run with one seed;
results/ keeps the positions and summary.csv of the runs made on this machine. A search does not change
the configuration: copy the best point (the highest NDCG@10, printed at the end, from this machine's
runs) into models.<family>.params. The same for cap, after the search: copy the cap into
features.history.max_len; its runs are made here one after the other, nothing logged online.

The tables, figures and tests of the results are in notebooks/02_modelli.ipynb, which reads results/.

A variant is the configuration with --override key.sub=value (values read as YAML) or --override-file
file.yaml; its results go to its own --out and its sweeps are named after --variant (default: the
name of the --out folder, "main" for results/). Every agent of a sweep must run the same code and
configuration (checked). Entity and project from .env (see .env.example); wandb login once per
machine. Every command also writes what it prints to log/<command>_<date>_<time>.log.

The raw PitchBook files must be in data/pitchbook/ (never versioned) unless data/processed/<key>/
already holds the common tables.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("tables", "search", "cap", "experiments")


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
    ap.add_argument(
        "--model",
        nargs="+",
        choices=("random", "LightGBM", "AttentionMoE", "Attention"),
        help="search: the family whose space is searched (one); experiments: only the runs of these models",
    )
    ap.add_argument("--block", nargs="+", help="experiments: only these blocks of sweeps.experiments.blocks (rq1, ...)")
    ap.add_argument(
        "--stage",
        choices=("val", "test", "test_train_only"),
        default="val",
        help="experiments: val (default), test, or test_train_only (no refit on the validation year)",
    )
    ap.add_argument("--sweep-id", help="join this W&B sweep instead of creating one (another machine)")
    ap.add_argument("--count", type=int, help="at most this many runs on this machine")
    ap.add_argument(
        "--no-wandb", action="store_true", help="nothing logged online: the runs (or the search) on this machine only"
    )
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--variant", help="name of the variant (default: the --out folder name, main for results)")
    ap.add_argument("--override", nargs="+", default=[], metavar="KEY=VALUE", help="configuration variant")
    ap.add_argument("--override-file", help="configuration variant from a YAML file")
    ap.add_argument("--no-log", action="store_true", help="do not write log/<command>_<time>.log")
    args = ap.parse_args(argv)
    if args.command == "search" and (len(args.model or []) != 1 or args.model == ["random"]):
        ap.error("search needs --model with one of LightGBM, AttentionMoE, Attention")
    if args.block and args.stage == "test_train_only":
        ap.error("--stage test_train_only runs sweeps.experiments.train_only, not a block")
    return args


def variant_name(args: argparse.Namespace) -> str:
    """``--variant``, else the name of the ``--out`` folder ("main" for the default results/)."""
    if args.variant:
        return args.variant
    name = Path(args.out).resolve().name
    return "main" if name == "results" else name


def run(args: argparse.Namespace) -> None:
    warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked")
    warnings.filterwarnings("ignore", message="Valid config keys have changed in V2")  # sweeps, local search
    warnings.filterwarnings("ignore", message="The optimal value found for dimension")  # its Gaussian process
    # the transformers' training curve (loss and NDCG@10 of each epoch) and the epochs they choose, in the log
    logging.basicConfig(format="%(message)s", stream=sys.stderr, force=True)
    logging.getLogger("pipeline").setLevel(logging.INFO)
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
    tables, events, person_features = store.load_common(pipeline)  # read from data/processed/, built the first time
    print(f"[{time.time() - start:7.0f} s] common tables: {store.PROCESSED_DIR / store.key(pipeline)}", flush=True)
    if args.command == "tables":
        for name in schema.SCHEMA:
            print(f"  {name:15} {tables[name].height:>10,} rows")
        print(f"  {'events':15} {events.height:>10,} rows")
        return
    tables = {n: t for n, t in tables.items() if n in schema.SCHEMA}
    if args.command == "cap":
        todo = X.cap_runs(pipeline)[: args.count]
        for cap, r in todo:
            print(f"[{time.time() - start:7.0f} s] cap {cap}", flush=True)
            p = X.with_cap(pipeline, cap)
            X.execute(r, V.build_choice_data(events, tables, p, person_features), p, X.cap_folder(args.out, cap))
        if len(todo) == len(X.cap_runs(pipeline)):
            print(X.cap_table(args.out, pipeline).write_csv(float_precision=4), flush=True)
            print("cap, to copy into features.history.max_len:", X.choose_cap(args.out, pipeline), flush=True)
        return
    data = V.build_choice_data(events, tables, pipeline, person_features)
    variant, out = variant_name(args), Path(args.out)
    print(f"[{time.time() - start:7.0f} s] data ready", flush=True)
    search = args.command == "search"
    runs = [] if search else X.experiment_runs(pipeline, args.stage, args.block, args.model)

    if args.no_wandb and search:
        X.local_search(pipeline, args.model[0], variant, data, out, args.count)
    elif args.no_wandb:
        for r in runs[: args.count]:
            X.execute(r, data, pipeline, out)
    else:
        import wandb

        from pipeline.tracking import WandbTracker

        overrides = args.override + ([f"file={args.override_file}"] if args.override_file else [])
        tracker = WandbTracker(pipeline, variant, overrides)
        if args.sweep_id:
            sweep_id = args.sweep_id
        else:
            sweep = (
                X.search_sweep(pipeline, args.model[0], variant)
                if search
                else X.experiment_sweep(pipeline, args.stage, variant, runs)
            )
            sweep_id = wandb.sweep(sweep, project=tracker.project, entity=tracker.entity)
            print(f"sweep {sweep_id}: other machines join with --sweep-id {sweep_id}", flush=True)

        def agent_run() -> None:
            with wandb.init(dir=ROOT / "log") as w:
                r = X.run_from_sweep(dict(w.config), pipeline)
                tracker.start(r["stage"], r["window"], X.name(r), r["settings"], pipeline, run=w, seed=r["seed"])
                X.execute(r, data, pipeline, out, log=lambda pos, m, d, e: tracker.record(w, pos, pipeline, m, d, e))

        wandb.agent(sweep_id, function=agent_run, project=tracker.project, entity=tracker.entity, count=args.count)
    if search and (out / "search" / "summary.csv").exists():
        family = args.model[0]
        print(f"best on this machine, to copy into models.{family}.params:", X.best(out, family), flush=True)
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
