#### Compare daily yes/no performance with and without the self-reported bleed predictor.
#### Read saved probabilities for tomorrow through day three and select cutoffs on validation
#### participants. Save held-out confusion counts and paired intervals without fitting any models.

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onset_prediction import protocol
from onset_prediction.classification import (FAMILIES, THRESHOLDS, bootstrap_classification,
                                             classification_interval, classify_family, load_saved, summarise)
from onset_prediction.freezing import check_results_destination, read_json, verify_hashes, versions
from onset_prediction.workflow import source_hashes, write_json
from preprocessing import file_sha256


METRICS = ("balanced_accuracy", "sensitivity", "precision")
SHARED = ("participant_folds.csv", "validation_fold_assignments.csv", "bootstrap_participants.csv")
PREDICTION_FILES = ("test_predictions.csv", "validation_predictions.csv", "selected_settings.csv")
GROUP = ["model_family", "input_set"]
RESULTS = protocol.ROOT.parent / "results"


def check_horizon(frozen):
    #### Require the same future-only outcome for both archived probability evaluations.
    if read_json(frozen / "evaluation_protocol.json")["horizon_days"] != protocol.horizon_days(1):
        raise ValueError("This assessment requires the next three calendar days starting tomorrow")


def load_inputs(results):
    #### Verify saved probabilities, settings, test cohorts and assignments before choosing cutoffs.
    augmented = results / "onset_bleed_2022_v1"
    frozen, evaluation = (augmented / name for name in ("frozen", "evaluation"))
    path = frozen / "freeze_manifest.json"
    files = [path, evaluation / "output_manifest.json"]
    manifest = read_json(files[1])
    if manifest["status"] != "complete" or manifest["freeze_sha256"] != file_sha256(path):
        raise ValueError("The saved bleed evaluation does not match its freeze")
    verify_hashes(manifest["files"], evaluation)
    verify_hashes(read_json(path)["files"], frozen)
    check_horizon(frozen)

    saved = {}
    reference = results / FAMILIES["logistic_regression"][0] / "frozen"
    for family, folder in (("logistic_regression", "logistic"), ("random_forest", "forest")):
        old_frozen, old_evaluation, original = load_saved(results, family)
        check_horizon(old_frozen)
        if any(file_sha256(old_frozen / name) != file_sha256(frozen / name) for name in SHARED):
            raise ValueError("The sensor-only and bleed runs must share participant folds and draws")
        if file_sha256(old_frozen / "observations.csv") != file_sha256(reference / "observations.csv"):
            raise ValueError("The sensor-only model families must share the same observation cohort")
        paths = [evaluation / folder / name for name in PREDICTION_FILES]
        saved[family] = {False: original, True: tuple(pd.read_csv(path) for path in paths)}
        files.extend([*paths, old_frozen / "freeze_manifest.json", old_evaluation / "output_manifest.json",
                      *(old_evaluation / name for name in PREDICTION_FILES)])
    inputs = {str(path): file_sha256(path) for path in [*files, *(frozen / name for name in SHARED),
                                                      reference / "observations.csv"]}
    return reference, saved, inputs


def paired_versions(data, key):
    #### Require a unique matching row for every configuration, or for every configuration and draw.
    before = data.loc[~data.bleed_timing].set_index(key).sort_index()
    after = data.loc[data.bleed_timing].set_index(key).sort_index()
    if not before.index.is_unique or not after.index.is_unique or not before.index.equals(after.index):
        raise ValueError("Sensor-only and bleed metrics must be paired on identical keys")
    return before, after


def compare_metrics(pooled, bootstrap):
    #### Calculate changes in metric proportions and intervals using matched participant draws.
    before, after = paired_versions(pooled, GROUP)
    original_draws, bleed_draws = paired_versions(bootstrap, [*GROUP, "replicate"])
    differences = bleed_draws[list(METRICS)] - original_draws[list(METRICS)]
    rows = []
    for family, inputs in before.index:
        key = (family, inputs)
        for metric in METRICS:
            old, new = before.loc[key, metric], after.loc[key, metric]
            rows.append({"model_family": family, "input_set": inputs, "metric": metric,
                         "sensor_only": old, "with_bleed_timing": new, "difference": new - old,
                         **classification_interval(differences.loc[key, metric])})
    return pd.DataFrame(rows)


def assess(saved, observations, assignments, validation_folds, draws):
    #### Apply the existing validation threshold rule to each saved model and feature variant.
    classified = [tuple(table.assign(bleed_timing=variant) for table in classify_family(
        family, FAMILIES[family][1], inputs, observations, assignments, validation_folds))
        for family, variants in saved.items() for variant, inputs in variants.items()]
    predictions, thresholds, scores = [pd.concat(items, ignore_index=True) for items in zip(*classified)]

    #### Keep the two feature variants distinct when counting held-out decisions and drawing intervals.
    pooled, folds, bootstrap = [], [], []
    for variant, subset in predictions.groupby("bleed_timing"):
        summary, per_fold = summarise(subset)
        pooled.append(summary.assign(bleed_timing=variant))
        folds.append(per_fold.assign(bleed_timing=variant))
        bootstrap.append(bootstrap_classification(subset, draws).assign(bleed_timing=variant))
    pooled, folds, bootstrap = [pd.concat(frames, ignore_index=True) for frames in (pooled, folds, bootstrap)]
    return {"test_classifications": predictions, "selected_thresholds": thresholds,
            "threshold_validation_scores": scores, "pooled_metrics": pooled, "fold_metrics": folds,
            "bootstrap_metrics": bootstrap, "paired_metrics": compare_metrics(pooled, bootstrap)}


def run_assessment(results, destination):
    #### Freeze the supplementary scoring rule and write new results with their provenance.
    check_results_destination(destination, [results / "onset_bleed_2022_v1",
                                            *(results / name for name, _ in FAMILIES.values())])
    reference, saved, inputs = load_inputs(results)
    observations, assignments, validation_folds, draws = [pd.read_csv(reference / name)
                                                            for name in ("observations.csv", *SHARED)]
    if len(draws) != 2000 or not draws.replicate.is_unique:
        raise ValueError("Expected 2,000 distinct saved participant draws")
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "assessment_protocol.json", {
        "version": "onset-bleed-daily-classification-v1", "horizon_days": protocol.horizon_days(1),
        "model_setting": "previously_selected_by_mean_validation_average_precision",
        "threshold_grid": THRESHOLDS.tolist(), "selection": "mean_validation_balanced_accuracy",
        "tie_break": "higher_threshold", "positive_rule": "probability >= threshold",
        "bootstrap_resamples": len(draws), "bootstrap_seed": protocol.SEED + 1,
        "bootstrap_scope": "conditional_on_fitted_models_and_selected_thresholds",
        "inputs": inputs, "sources": source_hashes(), "versions": versions()})
    tables = assess(saved, observations, assignments, validation_folds, draws)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    write_json(destination / "output_manifest.json", {"files": {
        path.name: file_sha256(path) for path in sorted(destination.iterdir()) if path.is_file()}})
    return tables["paired_metrics"]


def main():
    #### Run the future-only assessment using the existing saved model probabilities.
    parser = argparse.ArgumentParser(description="Compare daily yes/no onset forecasts with and without bleed timing.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "onset_bleed_classification_2022_v1")
    args = parser.parse_args()
    print(run_assessment(RESULTS, args.output_dir).to_string(index=False))


if __name__ == "__main__":
    main()
