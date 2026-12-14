#### Compare three-day luteal phase onset forecasts with and without personal history.
#### Refit both model families on current sensor values using the frozen 2022 cohort and
#### participant folds. Compare against the archived full models on the same held-out days
#### and bootstrap draws. Save feature settings, predictions, thresholds and paired metrics.

import argparse
from pathlib import Path
import shutil
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onset_prediction import protocol
from onset_prediction.bleed_experiment import file_hashes, load_baselines
from onset_prediction.classification import (FAMILIES, THRESHOLDS, bootstrap_classification,
                                             classification_interval, classify_family, summarise)
from onset_prediction.evaluation import check_shared_replacements, fit_test_folds, probability_tables
from onset_prediction.forest_freezing import SHARED_FILES, forest_record, read_shared_snapshot
from onset_prediction.freezing import check_results_destination, evaluation_record, read_json
from onset_prediction.freezing import verify_hashes, versions
from onset_prediction.horizon_comparison import RESULTS
from onset_prediction.metrics import INPUT_SETS, bootstrap_metrics, interval_record, summary_tables
from onset_prediction.workflow import source_hashes, write_json
from preprocessing import file_sha256


VERSION = "2026-12-14-onset-current-values-v1"
PREDICTION_FILES = ("test_predictions", "validation_predictions", "selected_settings")
DAILY_METRICS = ("balanced_accuracy", "sensitivity", "precision")
FULL = "with_history"
CURRENT = "current_values"


def experiment_record():
    #### Save the reduced predictor lists and the unchanged model and assessment rules.
    features = {name: protocol.feature_columns(name, include_history=False) for name in INPUT_SETS}
    models = {"logistic_regression": evaluation_record(), "random_forest": forest_record()}
    for settings in models.values():
        settings["feature_sets"] = features
    return {"version": VERSION, "horizon_days": protocol.horizon_days(1), "models": models,
            "cohort": "original_history_eligible_days_outcomes_and_participant_folds",
            "thresholds": {"grid": THRESHOLDS.tolist(), "selection": "mean_validation_balanced_accuracy",
                           "tie_break": "higher_threshold", "positive_rule": "probability >= threshold"},
            "comparison": "with_history_minus_current_values", "bootstrap_pairing": "archived_draws"}


def load_full_classification_inputs(baselines, inputs):
    #### Match the archived validation probabilities and settings to the verified test probabilities.
    saved = {}
    for family, (folder, _) in FAMILIES.items():
        evaluation = RESULTS / folder / "evaluation"
        manifest = read_json(evaluation / "output_manifest.json")["files"]
        names = [f"{name}.csv" for name in PREDICTION_FILES[1:]]
        verify_hashes({name: manifest[name] for name in names}, evaluation)
        saved[family] = (baselines[family][0], *(pd.read_csv(evaluation / name) for name in names))
        inputs.update(file_hashes(evaluation / name for name in names))
    return saved


def freeze_inputs(destination, baseline, inputs):
    #### Audit frozen outcome classes, represented onsets, predictor availability and folds.
    snapshot = read_shared_snapshot(baseline)
    destination.mkdir(parents=True)
    for name in SHARED_FILES:
        if name != "observations.csv":
            shutil.copyfile(baseline / name, destination / name)
    write_json(destination / "evaluation_protocol.json", experiment_record())
    write_json(destination / "software_versions.json", versions())
    manifest = {"version": VERSION, "models_fitted": False,
                "inputs": {**inputs, **file_hashes(baseline / name for name in SHARED_FILES)},
                "sources": source_hashes(), "files": file_hashes(destination.iterdir())}
    write_json(destination / "freeze_manifest.json", manifest)
    verify_hashes(manifest["inputs"])
    verify_hashes(manifest["sources"], protocol.ROOT)
    verify_hashes(manifest["files"])
    return snapshot


def average_precision_change(full, current, full_bootstrap, current_bootstrap):
    #### Subtract scores within each input set and within the same participant draw.
    if not full_bootstrap.replicate.is_unique or not full_bootstrap.replicate.equals(current_bootstrap.replicate):
        raise ValueError("Average precision requires identical, unique bootstrap replicate IDs")
    keys = ["model_family", "input_set"]
    metric = "average_precision"
    before = current.loc[current.metric.eq(metric)].set_index(keys).sort_index()
    after = full.loc[full.metric.eq(metric)].set_index(keys).sort_index()
    if not before.index.is_unique or not before.index.equals(after.index):
        raise ValueError("Average precision requires matching model and input configurations")
    rows = []
    for family, inputs in before.index:
        column = f"{inputs}_{metric}"
        old, new = before.loc[(family, inputs), "estimate"], after.loc[(family, inputs), "estimate"]
        changes = full_bootstrap[column].to_numpy() - current_bootstrap[column].to_numpy()
        rows.append({"model_family": family, "input_set": inputs, CURRENT: old, FULL: new,
                     "difference": new - old, **interval_record(changes)})
    return pd.DataFrame(rows)


def write_tables(directory, tables):
    #### Use consistent names for saved prediction, fitting and assessment tables.
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False)


def evaluate_current(destination, snapshot, family):
    #### Tune and refit each current-value model, then score pooled held-out probabilities.
    observations, test, validation, draws = snapshot
    models = destination / "models"
    models.mkdir(parents=True)
    fitted = fit_test_folds(observations, test, validation, models, family, include_history=False)
    for table in ("fitted_parameters", "validation_parameters"):
        for name in INPUT_SETS:
            expected = set(protocol.feature_columns(name, include_history=False))
            actual = set(fitted[table].loc[fitted[table].input_set.eq(name), "feature"])
            if actual != expected:
                raise ValueError("A refitted model used unexpected predictors")
    test_predictions = fitted["test_predictions"]
    draws_current = bootstrap_metrics(test_predictions, draws)
    scores, _ = summary_tables(test_predictions, draws_current, family)
    write_tables(destination, {**fitted, "bootstrap_metrics": draws_current, "model_summary": scores})
    return fitted, scores, draws_current


def assess_daily(saved, snapshot, family):
    #### Select separate validation cutoffs and keep them fixed in the participant bootstrap.
    observations, test, validation, draws = snapshot
    held_out, thresholds, curves = classify_family(family, FAMILIES[family][1], saved,
                                                   observations, test, validation)
    pooled, folds = summarise(held_out)
    bootstrap = bootstrap_classification(held_out, draws)
    intervals = [{"model_family": family, "input_set": name, "metric": metric,
                  **classification_interval(group[metric])}
                 for name, group in bootstrap.groupby("input_set") for metric in DAILY_METRICS]
    return {"daily_pooled_metrics": pooled, "daily_fold_metrics": folds,
            "daily_bootstrap_metrics": bootstrap, "daily_metric_intervals": pd.DataFrame(intervals),
            "test_classifications": held_out, "selected_thresholds": thresholds,
            "threshold_validation_scores": curves}


def assess_family(destination, snapshot, family, full_saved, full_bootstrap):
    #### Verify shared test keys and retain the same probability and daily metrics for both variants.
    fitted, current_scores, current_bootstrap = evaluate_current(destination, snapshot, family)
    full_test = full_saved[0]
    full_scores, _ = summary_tables(full_test, full_bootstrap, family)
    changes = average_precision_change(full_scores, current_scores, full_bootstrap, current_bootstrap)
    current_saved = tuple(fitted[name] for name in PREDICTION_FILES)
    results = {}
    for variant, saved, scores in ((CURRENT, current_saved, current_scores), (FULL, full_saved, full_scores)):
        probability = probability_assessment(saved[0], family)
        daily = assess_daily(saved, snapshot, family)
        for name, frame in {**probability, **daily, "probability_intervals": scores}.items():
            results.setdefault(name, []).append(frame.assign(variant=variant))
    return {name: pd.concat(frames, ignore_index=True) for name, frames in results.items()}, changes


def probability_assessment(predictions, family):
    #### Label the reused probability tables so that they can be paired with daily metrics.
    return {name: table.assign(model_family=family)
            for name, table in probability_tables(predictions, family).items()}


def pooled_metrics(tables):
    #### Put the six thesis metrics on one row for each model, input set and feature variant.
    keys = ["variant", "model_family", "input_set"]
    probability = tables["probability_summary"]
    daily = tables["daily_pooled_metrics"]
    pooled = probability.merge(daily[keys + list(DAILY_METRICS)], on=keys, validate="one_to_one")
    if len(pooled) != len(probability) or len(pooled) != len(daily):
        raise ValueError("Probability and daily metrics must cover the same configurations")
    return pooled


def write_report(destination, data, pooled, changes):
    #### Summarise the held-out estimates and paired average-precision differences.
    lines = ["# Three-day forecasts with and without personal history", "",
             f"Both feature variants use {len(data):,} days from {data.id.nunique()} participants, "
             f"with {int(data[protocol.TARGET].sum())} positive days ({data[protocol.TARGET].mean():.2%}).",
             "Each current-value model was tuned and refitted on the original participant folds. "
             "Daily thresholds were selected using validation participants for each variant.", "",
             "| Model | Inputs | Features | AP | ROC-AUC | Balanced accuracy | Sensitivity | Precision | Brier |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in pooled.itertuples(index=False):
        lines.append(f"| {row.model_family} | {row.input_set} | {row.variant} | {row.average_precision:.4f} | "
                     f"{row.roc_auc:.4f} | {row.balanced_accuracy:.2%} | {row.sensitivity:.2%} | "
                     f"{row.precision:.2%} | {row.brier_score:.4f} |")
    lines += ["", "| Model | Inputs | AP change after adding history [95% CI] |",
              "| --- | --- | ---: |"]
    for row in changes.itertuples(index=False):
        lines.append(f"| {row.model_family} | {row.input_set} | {row.difference:+.4f} "
                     f"[{row.ci_lower:+.4f}, {row.ci_upper:+.4f}] |")
    lines += ["", "Intervals use the original 2,000 paired participant draws and are conditional on "
              "the fitted cross-validation models. The comparison applies to days that met the "
              "full model's history requirements.", "",
              "See `calibration_bins.csv` for observed frequencies, mean probabilities and counts "
              "in all ten fixed bins for each model, input set and feature variant.", ""]
    (destination / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def save_comparison(evaluation, frozen, observations, results, changes):
    #### Save combined tables and bind the output manifest to the verified input freeze.
    tables = {name: pd.concat([item[name] for item in results], ignore_index=True) for name in results[0]}
    fitted = [pd.read_csv(evaluation / folder / "fitted_parameters.csv") for folder, _ in FAMILIES.values()]
    check_shared_replacements(pd.concat(fitted, ignore_index=True))
    tables["pooled_metrics"] = pooled_metrics(tables)
    tables["average_precision_change"] = pd.concat(changes, ignore_index=True)
    write_tables(evaluation, tables)
    write_report(evaluation, observations, tables["pooled_metrics"], tables["average_precision_change"])
    paths = sorted(path for path in evaluation.rglob("*") if path.is_file())
    write_json(evaluation / "output_manifest.json", {"status": "complete", "version": VERSION,
               "freeze_sha256": file_sha256(frozen / "freeze_manifest.json"),
               "files": {str(path.relative_to(evaluation)): file_sha256(path) for path in paths}})
    return evaluation / "REPORT.md"


def run_comparison(output):
    #### Freeze and score the feature comparison in a new versioned results directory.
    output = Path(output).resolve()
    check_results_destination(output, [RESULTS / folder for folder, _ in FAMILIES.values()])
    baselines, inputs, baseline = load_baselines(first_day=1)
    full = load_full_classification_inputs(baselines, inputs)
    frozen, evaluation = output / "frozen", output / "evaluation"
    snapshot = freeze_inputs(frozen, baseline, inputs)
    results, changes = [], []
    for family, (folder, _) in FAMILIES.items():
        tables, difference = assess_family(evaluation / folder, snapshot, family, full[family], baselines[family][1])
        results.append(tables)
        changes.append(difference)
    return save_comparison(evaluation, frozen, snapshot[0], results, changes)


def main():
    #### Run the matched comparison for the next three calendar days starting tomorrow.
    parser = argparse.ArgumentParser(description="Compare three-day onset forecasts with and without personal history.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS / "onset_current_values_2022_v1")
    print(run_comparison(parser.parse_args().results_dir))


if __name__ == "__main__":
    main()
