#### Verify that tuning and refitting both model families can use the current values alone.
#### Check that held-out days are retained, replacement is training-only and the paired
#### average-precision difference subtracts estimates from the same bootstrap draws.

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from test_logistic import model_data
from onset_prediction import protocol
from onset_prediction.current_values import (average_precision_change, pooled_metrics,
                                             probability_assessment)
from onset_prediction.evaluation import evaluate_one


class CurrentValueTests(unittest.TestCase):
    def test_validation_and_refit_drop_both_history_features(self):
        #### Tune and refit without any history columns and a missing wearable measurement.
        features = protocol.feature_columns("combined", include_history=False)
        keys = protocol.KEY + [protocol.TARGET]
        data = model_data(range(1, 9))[keys + features]
        wearable = "sleeping_hr_bpm"
        data.loc[data.day_in_study.eq(1), wearable] = float("nan")
        development, testing = data.loc[data.id.le(6)], data.loc[data.id.gt(6)]
        assignments = pd.DataFrame({"id": range(1, 7), "validation_fold": [1, 2, 3, 1, 2, 3]})
        for family in ("logistic_regression", "random_forest"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as folder:
                tables = evaluate_one(development, testing, assignments, "combined", 1,
                                      Path(folder), family, include_history=False)
                fitted = tables["fitted_parameters"].set_index("feature")
                self.assertEqual(fitted.index.tolist(), features)
                self.assertEqual(fitted.loc[wearable, "training_median"], development[wearable].median())
                pd.testing.assert_frame_equal(tables["test_predictions"][keys], testing[keys])
                validation = tables["validation_parameters"]
                self.assertEqual(set(validation.feature), set(features))
                fold_one = validation.loc[validation.validation_fold.eq(1) & validation.feature.eq(wearable)]
                training = development.loc[~development.id.isin([1, 4]), wearable]
                self.assertTrue(fold_one.training_median.eq(training.median()).all())

    def test_change_pairs_bootstrap_replicates(self):
        #### A constant within-draw difference gives a degenerate interval even when AP varies.
        current = pd.DataFrame({"model_family": ["logistic_regression"], "input_set": ["combined"],
                                "metric": ["average_precision"], "estimate": [0.25]})
        full = current.assign(estimate=0.375)
        draws = pd.DataFrame({"replicate": [1, 2, 3], "combined_average_precision": [0.125, 0.25, 0.375]})
        full_draws = draws.assign(combined_average_precision=draws.combined_average_precision + 0.125)
        change = average_precision_change(full, current, full_draws, draws).iloc[0]
        self.assertEqual((change.difference, change.ci_lower, change.ci_upper), (0.125,) * 3)
        with self.assertRaisesRegex(ValueError, "bootstrap replicate IDs"):
            average_precision_change(full, current, full_draws.iloc[::-1], draws)

    def test_pooled_probability_and_daily_metrics_share_configuration_keys(self):
        #### Pair real probability summaries with daily rows, and reject missing configurations.
        family, variant = "logistic_regression", "current_values"
        data = model_data([1]).assign(probability=0.25, test_fold=1)
        predictions = pd.concat([data.assign(input_set=name) for name in ("glucose", "wearable", "combined")])
        tables = probability_assessment(predictions, family)
        probability = tables["probability_summary"].assign(variant=variant)
        daily = probability[["variant", "model_family", "input_set"]].assign(
            balanced_accuracy=0.5, sensitivity=1.0, precision=0.5)
        pair = {"probability_summary": probability, "daily_pooled_metrics": daily}
        self.assertEqual(len(pooled_metrics(pair)), 3)
        with self.assertRaisesRegex(ValueError, "same configurations"):
            pooled_metrics({**pair, "daily_pooled_metrics": daily.iloc[:-1]})
