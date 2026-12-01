#### Test class weighting for three-day luteal phase onset on the frozen 2022 cohort.
#### Compare the original forest with a forest that can select a positive-day weight in
#### participant-disjoint validation. Save held-out probabilities, calibration and paired
#### participant intervals. Precision at half recall describes the pooled ranking curve.

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onset_prediction import protocol
from onset_prediction.forest import create_forest, fit_forest, predict_forest
from onset_prediction.forest_freezing import VERSION as ORIGINAL_VERSION, read_shared_snapshot
from onset_prediction.freezing import check_results_destination, read_json, verify_hashes, versions
from onset_prediction.metrics import (INPUT_SETS, calibration_bins, interval_record,
                                      probability_metrics, validate_paired)
from onset_prediction.workflow import source_hashes, write_json
from preprocessing import file_sha256


RESULTS = protocol.ROOT.parent / "results"
ORIGINAL = RESULTS / "onset_forest_2022_v1"
FAMILY = "random_forest"
STRATEGIES = ("unweighted", "weight_selected")
WEIGHTS = (1, 2, 4, 8)
LEAVES = tuple(protocol.record()["models"][FAMILY]["min_samples_leaf"])
RECALL_TARGET = 0.5


def select_settings(scores):
    #### Maximise mean validation AP, preferring a smaller weight and then a larger leaf on ties.
    columns = ["positive_weight", "min_samples_leaf", "validation_fold"]
    expected = set(product(WEIGHTS, LEAVES, range(1, protocol.VALIDATION_FOLDS + 1)))
    if (scores.duplicated(columns).any() or set(scores[columns].itertuples(index=False, name=None)) != expected
            or not np.isfinite(scores.average_precision).all()):
        raise ValueError("Expected one finite AP for every weight, leaf size and validation fold")
    means = scores.groupby(columns[:2], as_index=False).average_precision.mean()
    ranked = means.sort_values(["average_precision", *columns[:2]], ascending=[False, True, False])
    return ranked.loc[ranked.positive_weight.eq(1)].iloc[0], ranked.iloc[0]


def validation_scores(development, assignments, inputs):
    #### Fit every candidate using training participants, and score on the matching validation fold.
    rows = []
    for fold, group in assignments.groupby("validation_fold"):
        in_validation = development.id.isin(group.id)
        training, assessing = development.loc[~in_validation], development.loc[in_validation]
        for weight, leaf in product(WEIGHTS, LEAVES):
            fitted = fit_forest(training, inputs, leaf, positive_weight=weight)
            prediction = assessing.assign(probability=predict_forest(fitted, assessing))
            rows.append({"validation_fold": fold, "positive_weight": weight,
                         "min_samples_leaf": leaf, **probability_metrics(prediction)})
    return pd.DataFrame(rows)


def evaluate(data, test, validation):
    #### Refit selected settings on the development sets and predict each held-out day once.
    predictions, tuning, settings = [], [], []
    for fold, group in test.groupby("test_fold"):
        in_test = data.id.isin(group.id)
        development, assessing = data.loc[~in_test], data.loc[in_test]
        assignments = validation.loc[validation.test_fold.eq(fold)]
        for inputs in INPUT_SETS:
            tags = {"test_fold": fold, "input_set": inputs}
            scores = validation_scores(development, assignments, inputs)
            tuning.append(scores.assign(**tags))
            for strategy, choice in zip(STRATEGIES, select_settings(scores)):
                weight, leaf = int(choice.positive_weight), int(choice.min_samples_leaf)
                fitted = fit_forest(development, inputs, leaf, positive_weight=weight)
                part = assessing[protocol.KEY + [protocol.TARGET]].assign(
                    probability=predict_forest(fitted, assessing), strategy=strategy,
                    model_family=FAMILY, **tags)
                predictions.append(part)
                settings.append({**tags, "strategy": strategy, "positive_weight": weight,
                                 "min_samples_leaf": leaf, "mean_validation_ap": choice.average_precision})
        print(f"Finished test fold {fold}/{protocol.TEST_FOLDS}", flush=True)
    return pd.concat(predictions, ignore_index=True), pd.concat(tuning, ignore_index=True), pd.DataFrame(settings)


def curve_metrics(labels, probabilities):
    #### Read pooled AP and the first whole group of tied scores that reaches half recall.
    if not labels.any():
        return {"average_precision": np.nan, "precision_at_half_recall": np.nan,
                "achieved_recall": np.nan, "true_positives": np.nan, "predicted_positives": np.nan}
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    index = np.flatnonzero(recall >= RECALL_TARGET)[-1]
    true_positives = round(recall[index] * labels.sum())
    return {"average_precision": float(-np.dot(np.diff(recall), precision[:-1])),
            "precision_at_half_recall": precision[index], "achieved_recall": recall[index],
            "true_positives": true_positives, "predicted_positives": round(true_positives / precision[index])}


def paired_draws(groups, draws):
    #### Use each saved whole-participant draw for both forests and all input sets.
    reference = groups[STRATEGIES[0], INPUT_SETS[0]]
    ids = reference.id.to_numpy()
    labels = reference[protocol.TARGET].to_numpy()
    probabilities = {key: frame.probability.to_numpy() for key, frame in groups.items()}
    positions = {person: np.flatnonzero(ids == person) for person in np.unique(ids)}
    rows = []
    for draw in draws.itertuples(index=False):
        indices = np.concatenate([positions[person] for person in json.loads(draw.participant_draw)])
        sampled = labels[indices]
        for inputs in INPUT_SETS:
            baseline, selected = [probabilities[strategy, inputs][indices] for strategy in STRATEGIES]
            a, b = [curve_metrics(sampled, scores) for scores in (baseline, selected)]
            rows.append({"replicate": draw.replicate, "input_set": inputs,
                         "average_precision": b["average_precision"] - a["average_precision"],
                         "precision_at_half_recall": b["precision_at_half_recall"] - a["precision_at_half_recall"],
                         "brier_score": np.mean((selected - sampled)**2 - (baseline - sampled)**2)})
    return pd.DataFrame(rows)


def summarise(predictions, draws):
    #### Report paired changes alongside absolute probability and calibration results.
    groups = {key: group.sort_values(protocol.KEY) for key, group in predictions.groupby(["strategy", "input_set"])}
    summary, bins = [], []
    for (strategy, inputs), group in groups.items():
        curve = curve_metrics(group[protocol.TARGET].to_numpy(), group.probability.to_numpy())
        scores = probability_metrics(group)
        np.testing.assert_allclose(curve.pop("average_precision"), scores["average_precision"], atol=1e-14)
        summary.append({"strategy": strategy, "input_set": inputs, **scores, **curve,
                        "mean_probability": group.probability.mean()})
        bins.append(calibration_bins(group).assign(strategy=strategy, input_set=inputs))
    metrics = pd.DataFrame(summary).set_index(["strategy", "input_set"])
    bootstrap = paired_draws(groups, draws)
    changes = []
    for inputs, group in bootstrap.groupby("input_set"):
        for metric in ("average_precision", "precision_at_half_recall", "brier_score"):
            baseline, selected = [metrics.at[(strategy, inputs), metric] for strategy in STRATEGIES]
            changes.append({"input_set": inputs, "metric": metric, "estimate": selected - baseline,
                            **interval_record(group[metric])})
    return metrics.reset_index(), pd.concat(bins, ignore_index=True), bootstrap, pd.DataFrame(changes)


def load_original(original):
    #### Verify historical files and settings before reusing the audited folds and baseline.
    frozen, evaluation = original / "frozen", original / "evaluation"
    freeze_manifest = read_json(frozen / "freeze_manifest.json")
    if freeze_manifest.get("version") != ORIGINAL_VERSION or freeze_manifest.get("status") != "frozen":
        raise ValueError("Expected the original three-day forest freeze")
    verify_hashes(freeze_manifest["files"], frozen)
    if read_json(frozen / "software_versions.json") != versions():
        raise ValueError("Use the original numerical environment to reproduce the baseline")
    saved_settings = read_json(frozen / "evaluation_protocol.json")
    if saved_settings["forest_implementation"] != create_forest(1).get_params():
        raise ValueError("The forest settings differ from the original evaluation")
    manifest = read_json(evaluation / "output_manifest.json")["files"]
    names = ("test_predictions.csv", "frozen_protocol_reference.json")
    verify_hashes({name: manifest[name] for name in names}, evaluation)
    reference = read_json(evaluation / names[1])
    if reference["manifest_sha256"] != file_sha256(frozen / "freeze_manifest.json"):
        raise ValueError("The saved baseline and freeze do not match")
    return read_shared_snapshot(frozen), pd.read_csv(evaluation / names[0])


def run(original, output):
    #### Freeze the follow-up design before fitting and save results in a new versioned folder.
    check_results_destination(output, (original,))
    (data, test, validation, draws), baseline = load_original(original)
    validate_paired(baseline, data, test, FAMILY)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "experiment_protocol.json", {
        "version": "onset-3d-forest-class-weight-v1", "seed": protocol.SEED, "bootstrap_seed": protocol.SEED + 1,
        "weights": WEIGHTS, "leaf_sizes": LEAVES, "recall_target": RECALL_TARGET,
        "selection": "mean_validation_ap_then_smaller_weight_then_larger_leaf",
        "bootstrap": "paired_saved_participant_draws_conditional_on_fitted_models",
        "precision": "first_attainable_pooled_precision_recall_point_at_or_above_target",
        "original": str(original.resolve()), "versions": versions(), "sources": source_hashes(),
        "inputs": {name: file_sha256(original / name) for name in (
            "frozen/freeze_manifest.json", "evaluation/output_manifest.json")}})
    predictions, tuning, settings = evaluate(data, test, validation)
    for strategy in STRATEGIES:
        validate_paired(predictions.loc[predictions.strategy.eq(strategy)], data, test, FAMILY)
    order = ["input_set", *protocol.KEY]
    reproduced = predictions.loc[predictions.strategy.eq("unweighted")].sort_values(order)
    np.testing.assert_allclose(reproduced.probability, baseline.sort_values(order).probability,
                               atol=1e-14, rtol=0)
    print(f"Calculating {len(draws)} paired participant resamples", flush=True)
    summary, bins, bootstrap, changes = summarise(predictions, draws)
    tables = {"test_predictions": predictions, "validation_scores": tuning, "selected_settings": settings,
              "fold_counts": pd.read_csv(original / "frozen/fold_feasibility.csv"), "metrics": summary,
              "calibration_bins": bins, "bootstrap_differences": bootstrap, "paired_differences": changes}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    write_json(output / "output_manifest.json", {
        "files": {path.name: file_sha256(path) for path in sorted(output.iterdir())}})


def main():
    #### Read the original evaluation and a fresh destination for the follow-up.
    parser = argparse.ArgumentParser(description="Compare class-weighted and unweighted onset forests.")
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--output", type=Path, default=RESULTS / "onset_forest_class_weight_2022_v1")
    args = parser.parse_args()
    run(args.original, args.output)


if __name__ == "__main__":
    main()
