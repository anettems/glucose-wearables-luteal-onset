#### Evaluate whether prior self-reported bleed timing improves the existing onset models.
#### Keep the frozen 2022 outcomes, sensor predictors, participant folds and bootstrap draws.
#### Refit both models with one extra predictor and compare to saved held-out probabilities.

import argparse
from pathlib import Path
import shutil
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onset_prediction import protocol
from onset_prediction.bleed_features import BLEED_FEATURE, BELOW_BLEED, BLEEDING, START_DAY
from onset_prediction.bleed_features import add_bleed_feature, bleed_starts, read_flow_diary
from onset_prediction.evaluation import check_shared_replacements, fit_test_folds, probability_tables
from onset_prediction.folds import audit_folds
from onset_prediction.forest_freezing import SHARED_FILES, forest_record, read_shared_snapshot
from onset_prediction.freezing import evaluation_record, read_json, verify_hashes, versions
from onset_prediction.horizon_comparison import FAMILIES, RESULTS, load_window
from onset_prediction.metrics import INPUT_SETS, METRICS, bootstrap_metrics, interval_record
from onset_prediction.metrics import probability_metrics, summary_tables
from onset_prediction.workflow import check_destinations, source_hashes, write_json
from preprocessing import file_sha256


VERSION = "2026-12-14-onset-bleed-v1"
RAW = protocol.ROOT / "data/raw/hormones_and_selfreport.csv"


def load_baselines(first_day):
    #### Verify the archived predictions, model settings, folds, outcome keys and draws.
    tag = "_today" if first_day == 0 else ""
    inputs, baselines, shared = {}, {}, {}
    for family, name in FAMILIES.items():
        root = RESULTS / f"onset_{name}{tag}_2022_v1"
        predictions, bootstrap, _ = load_window(root, family, first_day, inputs)
        frozen = root / "frozen"
        manifest = read_json(frozen / "freeze_manifest.json")
        family_shared = {name: manifest["files"][name] for name in SHARED_FILES}
        if shared and family_shared != shared:
            raise ValueError("The two sensor-only baselines used different frozen cohorts or draws")
        shared = family_shared

        settings = evaluation_record(first_day) if name == "logistic" else forest_record(first_day)
        saved = read_json(frozen / "evaluation_protocol.json")
        fields = ("horizon_days", "feature_sets", "models", f"{name}_implementation", "bootstrap")
        if any(saved[field] != settings[field] for field in fields):
            raise ValueError(f"Model or cohort settings differ from the saved {name} baseline")
        if read_json(frozen / "software_versions.json") != versions():
            raise ValueError(f"Numerical software differs from the saved {name} baseline")
        baselines[family] = predictions, bootstrap
    return baselines, inputs, frozen


def file_hashes(paths):
    #### Use absolute file names so that the new freeze can verify every input before fitting.
    return {str(path.resolve()): file_sha256(path) for path in paths}


def coverage_table(data):
    #### Count days with an observed start and quantify how far back those starts are.
    rows = []
    for label, group in (("all", data), ("positive", data.loc[data[protocol.TARGET].eq(1)]),
                         ("negative", data.loc[data[protocol.TARGET].eq(0)])):
        observed = group.dropna(subset=[BLEED_FEATURE])
        rows.append({"outcome": label, "participants": group.id.nunique(), "days": len(group),
                     "participants_with_start": observed.id.nunique(), "days_with_start": len(observed),
                     "days_without_start": len(group) - len(observed),
                     "observed_days_fraction": len(observed) / len(group),
                     "distinct_starts_used": observed[protocol.KEY[:2] + [START_DAY]].drop_duplicates().shape[0],
                     "median_days_since_start": observed[BLEED_FEATURE].median(),
                     "maximum_days_since_start": observed[BLEED_FEATURE].max()})
    return pd.DataFrame(rows)


def experiment_record(first_day):
    #### Record the added feature and complete versions of both unchanged model specifications.
    return {"version": VERSION, "horizon_days": protocol.horizon_days(first_day),
            "feature": {"name": BLEED_FEATURE, "source": RAW.name, "source_field": "flow_volume",
                        "start_reports": list(BLEEDING), "previous_day_reports": list(BELOW_BLEED),
                        "availability": "most_recent_identifiable_start_strictly_before_prediction_day",
                        "unknown": "median_from_training_participants_only; no_rows_removed"},
            "feature_sets": {name: protocol.feature_columns(name) + [BLEED_FEATURE] for name in INPUT_SETS},
            "logistic_regression": evaluation_record(first_day), "random_forest": forest_record(first_day),
            "estimand": "paired_metric_change_after_adding_bleed_timing_within_each_model_and_sensor_set"}


def freeze_experiment(processed, frozen, baseline, inputs, first_day):
    #### Audit the augmented cohort and save its inputs, assignments and settings before fitting.
    observations, test, validation, _ = read_shared_snapshot(baseline)
    starts = bleed_starts(read_flow_diary(RAW))
    data = add_bleed_feature(observations, starts)
    links = pd.read_csv(baseline / "reference_links.csv")
    counts, availability = audit_folds(data, links, test, validation, extra_features=(BLEED_FEATURE,))
    if not counts.feasible.all():
        raise ValueError("The added predictor failed the pre-fit cohort checks")

    processed.mkdir(parents=True, exist_ok=True)
    data.to_csv(processed / "observations.csv", index=False)
    starts.to_csv(processed / "bleed_starts.csv", index=False)
    frozen.mkdir(parents=True)
    for name in ("participant_folds.csv", "validation_fold_assignments.csv", "bootstrap_participants.csv",
                 "reference_links.csv"):
        shutil.copyfile(baseline / name, frozen / name)
    for name, frame in (("fold_feasibility", counts), ("feature_training_feasibility", availability),
                        ("bleed_coverage", coverage_table(data))):
        frame.to_csv(frozen / f"{name}.csv", index=False)
    write_json(frozen / "evaluation_protocol.json", experiment_record(first_day))
    write_json(frozen / "software_versions.json", versions())
    inputs = {**inputs, **file_hashes([RAW, *processed.iterdir(), protocol.document(first_day)])}
    files = {path.name: file_sha256(path) for path in sorted(frozen.iterdir())}
    write_json(frozen / "freeze_manifest.json", {"version": VERSION, "models_fitted": False,
               "inputs": inputs, "sources": source_hashes(), "files": files})


def load_experiment(processed, frozen, first_day):
    #### Reject changes to the settings, numerical environment or saved inputs before fitting.
    manifest = read_json(frozen / "freeze_manifest.json")
    verify_hashes(manifest["inputs"])
    verify_hashes(manifest["files"], frozen)
    if (manifest["version"] != VERSION or manifest["sources"] != source_hashes()
            or read_json(frozen / "evaluation_protocol.json") != experiment_record(first_day)
            or read_json(frozen / "software_versions.json") != versions()):
        raise ValueError("The experiment's frozen settings, sources or numerical software changed")
    return (pd.read_csv(processed / "observations.csv"), pd.read_csv(frozen / "participant_folds.csv"),
            pd.read_csv(frozen / "validation_fold_assignments.csv"),
            pd.read_csv(frozen / "bootstrap_participants.csv"))


def compare_to_saved(before, after, before_draws, after_draws):
    #### Compare probabilities on exactly the same test keys, labels, folds and participant draws.
    keys = ["model_family", "input_set", *protocol.KEY]
    before = before.set_index(keys).sort_index()
    after = after.set_index(keys).sort_index()
    matches = [protocol.TARGET, "test_fold"]
    if (not before.index.is_unique or not after.index.is_unique or not before[matches].equals(after[matches])
            or not before_draws.replicate.equals(after_draws.replicate)):
        raise ValueError("The saved and augmented forecasts must have identical keys, labels, folds and replicates")

    rows = []
    for (family, name), data in before.groupby(level=["model_family", "input_set"], sort=False):
        prior = probability_metrics(data)
        updated = probability_metrics(after.xs((family, name), level=["model_family", "input_set"]))
        for metric in METRICS:
            column = f"{name}_{metric}"
            rows.append({"model_family": family, "input_set": name, "metric": metric,
                         "sensor_only": prior[metric], "with_bleed_timing": updated[metric],
                         "difference": updated[metric] - prior[metric],
                         **interval_record(after_draws[column] - before_draws[column])})
    return pd.DataFrame(rows)


def evaluate_family(data, test, validation, draws, evaluation, family, baseline):
    #### Fit, score and save the augmented models, then pair them with the saved sensor-only models.
    models = evaluation / FAMILIES[family] / "models"
    models.mkdir(parents=True)
    tables = fit_test_folds(data, test, validation, models, family, include_bleed=True)
    predictions = tables["test_predictions"]
    tables.update(probability_tables(predictions, family))
    bootstrap = bootstrap_metrics(predictions, draws)
    tables["bootstrap_metrics"] = bootstrap
    tables["model_summary"], tables["paired_comparison"] = summary_tables(predictions, bootstrap, family)
    scores = compare_to_saved(baseline[0], predictions, baseline[1], bootstrap)
    for name, frame in tables.items():
        frame.to_csv(models.parent / f"{name}.csv", index=False)
    return scores, tables["fitted_parameters"]


def write_report(evaluation, scores, data, first_day):
    #### Summarise the paired average-precision changes and indicate where full metrics are saved.
    window = "tomorrow through day three" if first_day == 1 else "today through day two"
    days, positive = len(data), int(data[protocol.TARGET].sum())
    known = data[BLEED_FEATURE].notna().sum()
    lines = ["# Adding self-reported bleed timing to the three-day forecast", "",
             f"Window covers {window}. Both versions use {days:,} held-out days from "
             f"{data.id.nunique()} participants, with {positive} positive days ({positive / days:.1%}).",
             f"A prior bleed start was identifiable on {known:,} days ({known / days:.1%}).",
             "Missing timing values used the training median for the corresponding fit.", "",
             "| Model | Sensor inputs | Sensor-only AP | AP with bleed timing | Change [95% CI] |",
             "| --- | --- | ---: | ---: | ---: |"]
    for row in scores.loc[scores.metric.eq("average_precision")].itertuples(index=False):
        label = row.model_family.replace("_", " ").capitalize()
        lines.append(f"| {label} | {row.input_set} | {row.sensor_only:.3f} | {row.with_bleed_timing:.3f} | "
                     f"{row.difference:+.3f} [{row.ci_lower:+.3f}, {row.ci_upper:+.3f}] |")
    lines += ["", "The 95% intervals use 2,000 paired participant resamples and are conditional on the fitted models.",
              "Daily diary records provided the latest identifiable start before the prediction date. "
              "Missing reports and spotting can obscure the actual first bleed day.",
              "See `bleed_comparison.csv` for ROC-AUC and Brier score changes.", ""]
    if first_day == 0:
        lines += ["A same-day onset could have occurred before the 14:00 forecast.", ""]
    (evaluation / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_experiment(processed, output, first_day):
    #### Run the verified freeze and paired evaluation in fresh output directories.
    check_destinations(processed, output)
    baselines, inputs, baseline = load_baselines(first_day)
    frozen, evaluation = output / "frozen", output / "evaluation"
    freeze_experiment(processed, frozen, baseline, inputs, first_day)
    data, test, validation, draws = load_experiment(processed, frozen, first_day)
    results, parameters = [], []
    for family, baseline_predictions in baselines.items():
        scores, fitted = evaluate_family(data, test, validation, draws, evaluation, family, baseline_predictions)
        results.append(scores)
        parameters.append(fitted)
    check_shared_replacements(pd.concat(parameters, ignore_index=True))
    scores = pd.concat(results, ignore_index=True)
    scores.to_csv(evaluation / "bleed_comparison.csv", index=False)
    write_report(evaluation, scores, data, first_day)
    files = {str(path.relative_to(evaluation)): file_sha256(path)
             for path in sorted(evaluation.rglob("*")) if path.is_file()}
    write_json(evaluation / "output_manifest.json",
               {"status": "complete", "freeze_sha256": file_sha256(frozen / "freeze_manifest.json"), "files": files})
    return evaluation / "REPORT.md"


def main():
    #### Default to the future-only protocol and allow comparison to the existing window including today.
    parser = argparse.ArgumentParser(description="Evaluate adding reported bleed timing to onset probabilities.")
    parser.add_argument("--include-today", action="store_true")
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()
    tag = "onset_bleed_today_2022_v1" if args.include_today else "onset_bleed_2022_v1"
    processed = args.processed_dir or protocol.ROOT / "data/processed" / tag
    output = args.results_dir or RESULTS / tag
    print(run_experiment(processed, output, first_day=0 if args.include_today else 1))


if __name__ == "__main__":
    main()
