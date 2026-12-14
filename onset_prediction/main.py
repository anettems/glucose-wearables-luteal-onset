#### Prepare three-day onset inputs, freeze settings, or evaluate either model's probabilities.
#### Preparation retains the existing features; freezing verifies and saves the cohort and folds.
#### Each model family runs from its own verified freeze and saves paired results.

import argparse
from pathlib import Path
import sys


#### Allow this folder's entry point to be run directly from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onset_prediction import protocol
from onset_prediction.workflow import run_feasibility


def main(argv=None):
    #### Read stage-specific paths and run preparation, freezing or probability evaluation.
    parser = argparse.ArgumentParser(description="Prepare or evaluate three-day onset probabilities.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--freeze-logistic", action="store_true")
    modes.add_argument("--evaluate-logistic", action="store_true")
    modes.add_argument("--freeze-forest", action="store_true")
    modes.add_argument("--evaluate-forest", action="store_true")
    parser.add_argument("--processed-dir", type=Path, default=protocol.ROOT / "data/processed/primary_1400_2022")
    parser.add_argument("--preparation-dir", type=Path, default=protocol.ROOT.parent / "results/primary_1400_2022")
    parser.add_argument("--history-reference-dir", type=Path,
                        default=protocol.ROOT / "data/processed/trend_analysis_2022_v1")
    parser.add_argument("--include-today", action="store_true", help="Use calendar offsets 0, 1 and 2 at every stage.")
    parser.add_argument("--reuse-folds-from", type=Path, help="Audit and reuse a historical feasibility assignment.")
    for name in ("processed-output", "results", "frozen", "evaluation", "logistic-frozen",
                 "forest-frozen", "forest-evaluation"):
        parser.add_argument(f"--{name}-dir", type=Path)
    args = parser.parse_args(argv)
    args.first_day = 0 if args.include_today else 1
    set_output_paths(args)

    if args.freeze_logistic or args.evaluate_logistic:
        return run_logistic_stage(args)
    if args.freeze_forest or args.evaluate_forest:
        return run_forest_stage(args)
    return run_preparation(args)


def set_output_paths(args):
    #### Use separate defaults for each window and preserve explicitly supplied destinations.
    tag = "_today" if args.include_today else ""
    results = protocol.ROOT.parent / "results"
    preparation = f"onset_prediction{tag}_2022_v1"
    logistic = results / f"onset_logistic{tag}_2022_v1"
    forest = results / f"onset_forest{tag}_2022_v1"
    defaults = {"processed_output_dir": protocol.ROOT / "data/processed" / preparation,
                "results_dir": results / preparation, "frozen_dir": logistic / "frozen",
                "evaluation_dir": logistic / "evaluation", "logistic_frozen_dir": logistic / "frozen",
                "forest_frozen_dir": forest / "frozen", "forest_evaluation_dir": forest / "evaluation"}
    for name, path in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, path)


def run_forest_stage(args):
    #### Freeze shared logistic inputs or evaluate the forest using its verified current freeze.
    if args.freeze_forest:
        from onset_prediction.forest_freezing import freeze_forest
        result = freeze_forest(args.processed_output_dir, args.results_dir,
                               args.logistic_frozen_dir, args.forest_frozen_dir, args.first_day)
        print(f"Forest protocol frozen: {result['participants']} participants, {result['days']} days.")
        print(f"Frozen inputs: {result['directory']}")
        return result
    from onset_prediction.evaluation import run_forest
    result = run_forest(args.forest_frozen_dir, args.forest_evaluation_dir, args.first_day)
    print(f"Forest evaluation complete: {result.resolve()}")
    return result


def run_logistic_stage(args):
    #### Import modelling code only for the explicitly requested frozen logistic stage.
    if args.freeze_logistic:
        from onset_prediction.freezing import freeze_logistic
        result = freeze_logistic(args.processed_output_dir, args.results_dir, args.frozen_dir, args.first_day)
        print(f"Logistic protocol frozen: {result['participants']} participants, {result['days']} days.")
        print(f"Frozen inputs: {result['directory']}")
        return result
    from onset_prediction.evaluation import run_logistic
    result = run_logistic(args.frozen_dir, args.evaluation_dir, args.first_day)
    print(f"Logistic evaluation complete: {result.resolve()}")
    return result


def run_preparation(args):
    #### Preserve the original default preparation command and never overwrite earlier outputs.
    summary = run_feasibility(args.processed_dir, args.preparation_dir, args.history_reference_dir,
                              args.processed_output_dir, args.results_dir, args.first_day, args.reuse_folds_from)
    print(f"Feasible: {summary['feasible']}; {summary['participants']} participants, "
          f"{summary['usable_days']} days, {summary['positive_days']} positive days, "
          f"{summary['distinct_represented_starts']} distinct starts.")
    print(f"Report: {(args.results_dir / 'REPORT.md').resolve()}")
    if not summary["feasible"]:
        raise SystemExit("One or more planned cohorts failed feasibility; see saved counts.")
    return summary


if __name__ == "__main__":
    main()
