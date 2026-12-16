#### Compare two random-forest tuning grids for three-day luteal phase onset.
#### Reuse frozen features, outcomes, participant folds and bootstrap draws. Tune depth
#### and leaf size using validation average precision and compare the resulting held-out
#### rankings at matched sensitivities. The ROC points describe discrimination.

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onset_prediction import protocol
from onset_prediction.classification import validate_validation
from onset_prediction.forest import create_forest, fit_forest_estimator, predict_forest
from onset_prediction.forest_weighting import FAMILY, ORIGINAL, RESULTS, load_original
from onset_prediction.freezing import check_results_destination, versions
from onset_prediction.metrics import (INPUT_SETS, interval_record, probability_metrics,
                                      validate_paired)
from onset_prediction.workflow import source_hashes, write_json
from preprocessing import file_sha256


DEPTHS = (3, 5)
LEAVES = (1, 5, 10, 20)
PARAMETERS = ["max_depth", "min_samples_leaf"]
ORIGINAL_SETTINGS = protocol.record()["models"][FAMILY]
STRATEGIES = ("original_grid", "broader_grid")
SENSITIVITY_TARGETS = {50: 0.50, 70: 0.70}
METRICS = tuple(f"specificity_at_{percent}pct_sensitivity" for percent in SENSITIVITY_TARGETS)


def select_settings(scores):
    #### Rank by mean fold AP, then by larger leaves and shallower trees on exact ties.
    columns = PARAMETERS + ["validation_fold"]
    expected = set(product(DEPTHS, LEAVES, range(1, protocol.VALIDATION_FOLDS + 1)))
    if (scores.duplicated(columns).any()
            or set(scores[columns].itertuples(index=False, name=None)) != expected
            or not np.isfinite(scores.average_precision).all()):
        raise ValueError("Expected one finite AP for each setting and validation fold")
    means = scores.groupby(PARAMETERS, as_index=False).average_precision.mean()
    ranked = means.sort_values(["average_precision", "min_samples_leaf", "max_depth"],
                               ascending=[False, False, True])
    original = ranked.max_depth.eq(ORIGINAL_SETTINGS["max_depth"]) & ranked.min_samples_leaf.isin(
        ORIGINAL_SETTINGS["min_samples_leaf"])
    return ranked.loc[original].iloc[0], ranked.iloc[0]


def fit_candidate(training, inputs, max_depth, min_samples_leaf):
    #### Change only depth and minimum leaf size from the original unweighted forest.
    estimator = create_forest(1).set_params(max_depth=max_depth, min_samples_leaf=min_samples_leaf)
    return fit_forest_estimator(training, inputs, estimator)


def score_candidates(development, assignments, inputs):
    #### Fit every setting on each validation training complement and save its predictions.
    scores, predictions = [], []
    for fold, group in assignments.groupby("validation_fold"):
        assessing = development.id.isin(group.id)
        training, validation = development.loc[~assessing], development.loc[assessing]
        for depth, leaf in product(DEPTHS, LEAVES):
            fitted = fit_candidate(training, inputs, depth, leaf)
            tags = {"max_depth": depth, "min_samples_leaf": leaf, "validation_fold": fold}
            part = validation[protocol.KEY + [protocol.TARGET]].assign(
                probability=predict_forest(fitted, validation), **tags)
            predictions.append(part)
            scores.append({**tags, **probability_metrics(part)})
    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)


def evaluate(data, test, validation):
    #### Select within each development set and refit for its separate test participants.
    predictions, tuning, settings, retained = [], [], [], []
    for fold, group in test.groupby("test_fold"):
        in_test = data.id.isin(group.id)
        development, assessing = data.loc[~in_test], data.loc[in_test]
        assignments = validation.loc[validation.test_fold.eq(fold)]
        for inputs in INPUT_SETS:
            tags = {"test_fold": fold, "input_set": inputs, "model_family": FAMILY}
            scores, candidates = score_candidates(development, assignments, inputs)
            tuning.append(scores.assign(**tags))
            for strategy, choice in zip(STRATEGIES, select_settings(scores)):
                depth, leaf = (int(choice[name]) for name in PARAMETERS)
                selected = candidates.loc[candidates.max_depth.eq(depth)
                                          & candidates.min_samples_leaf.eq(leaf)]
                validate_validation(selected, data, test, validation, fold)
                retained.append(selected.assign(strategy=strategy, **tags))
                settings.append({**tags, "strategy": strategy, "max_depth": depth,
                                 "min_samples_leaf": leaf, "mean_validation_ap": choice.average_precision})
                fitted = fit_candidate(development, inputs, depth, leaf)
                predictions.append(assessing[protocol.KEY + [protocol.TARGET]].assign(
                    probability=predict_forest(fitted, assessing), strategy=strategy, **tags))
        print(f"Finished test fold {fold}/{protocol.TEST_FOLDS}", flush=True)
    return {"test_predictions": pd.concat(predictions, ignore_index=True),
            "validation_scores": pd.concat(tuning, ignore_index=True),
            "selected_settings": pd.DataFrame(settings),
            "validation_predictions": pd.concat(retained, ignore_index=True)}


def matched_specificities(labels, probabilities):
    #### Find the highest specificity at each exact target on the pooled ROC curve.
    if labels.min() == labels.max():
        return dict.fromkeys(METRICS, np.nan)
    false_positive_rate, sensitivity, _ = roc_curve(labels, probabilities, drop_intermediate=False)
    values = {}
    for metric, target in zip(METRICS, SENSITIVITY_TARGETS.values()):
        upper = np.searchsorted(sensitivity, target, side="left")
        rate = false_positive_rate[upper]
        if sensitivity[upper] > target:
            #### Interpolate between adjacent thresholds when a discrete jump straddles the target.
            lower = upper - 1
            share = (target - sensitivity[lower]) / (sensitivity[upper] - sensitivity[lower])
            rate = false_positive_rate[lower] + share * (rate - false_positive_rate[lower])
        values[metric] = 1 - rate
    return values


def matched_summary(data):
    #### Calculate ranking and probability performance on one paired collection of held-out days.
    return {**probability_metrics(data), **matched_specificities(
        data[protocol.TARGET].to_numpy(), data.probability.to_numpy())}


def paired_draws(groups, draws):
    #### Retain repeated participants and pair each draw across the two grids and three input sets.
    reference = groups[STRATEGIES[0], INPUT_SETS[0]]
    ids, labels = reference.id.to_numpy(), reference[protocol.TARGET].to_numpy()
    positions = {person: np.flatnonzero(ids == person) for person in np.unique(ids)}
    probabilities = {key: frame.probability.to_numpy() for key, frame in groups.items()}
    rows = []
    for draw in draws.itertuples(index=False):
        indices = np.concatenate([positions[person] for person in json.loads(draw.participant_draw)])
        for inputs in INPUT_SETS:
            baseline, broader = [matched_specificities(labels[indices], probabilities[key, inputs][indices])
                                 for key in STRATEGIES]
            rows.append({"replicate": draw.replicate, "input_set": inputs,
                         **{name: broader[name] - baseline[name] for name in METRICS}})
    return pd.DataFrame(rows)


def summarise(predictions, draws):
    #### Report matched ROC points with fold stability and paired percentile intervals.
    groups = {key: group.sort_values(protocol.KEY)
              for key, group in predictions.groupby(["strategy", "input_set"])}
    metrics = pd.DataFrame([{"strategy": strategy, "input_set": inputs, **matched_summary(group)}
                            for (strategy, inputs), group in groups.items()])
    folds = pd.DataFrame([{"strategy": strategy, "input_set": inputs, "test_fold": fold,
                           **matched_summary(part)}
                          for (strategy, inputs), group in groups.items()
                          for fold, part in group.groupby("test_fold")])
    bootstrap = paired_draws(groups, draws)
    indexed = metrics.set_index(["strategy", "input_set"])
    differences = []
    for inputs, group in bootstrap.groupby("input_set"):
        for metric in METRICS:
            baseline, broader = (indexed.at[(name, inputs), metric] for name in STRATEGIES)
            differences.append({"input_set": inputs, "metric": metric, "estimate": broader - baseline,
                                **interval_record(group[metric])})
    return {"metrics": metrics, "fold_metrics": folds, "bootstrap_differences": bootstrap,
            "paired_differences": pd.DataFrame(differences)}


def freeze_experiment(original, output):
    #### Record the grid, matched comparisons and input provenance before fitting any models.
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "experiment_protocol.json", {
        "version": "onset-3d-forest-grid-v1", "horizon_days": [1, 2, 3],
        "seed": protocol.SEED, "bootstrap_seed": protocol.SEED + 1,
        "depths": DEPTHS, "leaf_sizes": LEAVES, "fixed_estimator": create_forest(1).get_params(),
        "forests": "only_max_depth_and_min_samples_leaf_vary",
        "selection": "mean_validation_ap_then_larger_leaf_then_shallower_depth",
        "primary_sensitivity": SENSITIVITY_TARGETS[50], "secondary_sensitivity": SENSITIVITY_TARGETS[70],
        "specificity": "pooled_held_out_roc_at_exact_sensitivity_with_adjacent_point_interpolation",
        "bootstrap": "paired_saved_participant_draws_conditional_on_fitted_models",
        "original": str(original.resolve()), "versions": versions(), "sources": source_hashes(),
        "inputs": {name: file_sha256(original / name) for name in (
            "frozen/freeze_manifest.json", "evaluation/output_manifest.json")}})


def run(original, output):
    #### Verify the original freeze, reproduce the baseline and save a separate experiment.
    check_results_destination(output, (original,))
    (data, test, validation, draws), baseline = load_original(original)
    validate_paired(baseline, data, test, FAMILY)
    freeze_experiment(original, output)
    tables = evaluate(data, test, validation)
    predictions = tables["test_predictions"]
    for strategy in STRATEGIES:
        validate_paired(predictions.loc[predictions.strategy.eq(strategy)], data, test, FAMILY)
    order = ["input_set", *protocol.KEY]
    reproduced = predictions.loc[predictions.strategy.eq(STRATEGIES[0])].sort_values(order)
    np.testing.assert_allclose(reproduced.probability, baseline.sort_values(order).probability,
                               atol=1e-14, rtol=0)
    print(f"Original predictions reproduced. Calculating {len(draws)} paired resamples", flush=True)
    tables.update(summarise(predictions, draws))
    tables["fold_counts"] = pd.read_csv(original / "frozen/fold_feasibility.csv")
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    write_json(output / "output_manifest.json", {
        "files": {path.name: file_sha256(path) for path in sorted(output.iterdir())}})


def main():
    #### Read the original evaluation and choose a fresh destination for the follow-up.
    parser = argparse.ArgumentParser(description="Compare random-forest grids at matched sensitivity.")
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--output", type=Path, default=RESULTS / "onset_forest_grid_2022_v1")
    args = parser.parse_args()
    run(args.original, args.output)


if __name__ == "__main__":
    main()
