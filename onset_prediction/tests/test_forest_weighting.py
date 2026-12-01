#### Check the class-weighted follow-up using synthetic validation and prediction data.
#### Verify the original weight, selection ties, precision at half recall and paired draws.

from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onset_prediction import protocol
from onset_prediction.forest import create_forest, fit_forest, predict_forest
from onset_prediction.forest_weighting import (
    LEAVES, STRATEGIES, WEIGHTS, curve_metrics, paired_draws, select_settings,
)
from onset_prediction.metrics import INPUT_SETS
from test_logistic import model_data


class ForestWeightingTests(unittest.TestCase):
    def test_weight_keeps_training_medians_and_unweighted_default(self):
        #### Weight only changes the estimator and keeps the original unweighted fit available.
        training, assessment = model_data([1, 2, 3, 4]), model_data([5])
        baseline = fit_forest(training, "combined", 5)
        unweighted = fit_forest(training, "combined", 5, positive_weight=1)
        weighted = fit_forest(training, "combined", 5, positive_weight=4)
        self.assertIsNone(unweighted.estimator.class_weight)
        self.assertEqual(weighted.estimator.class_weight, {0: 1, 1: 4})
        np.testing.assert_array_equal(predict_forest(baseline, assessment),
                                      predict_forest(unweighted, assessment))
        pd.testing.assert_series_equal(weighted.medians, baseline.medians)
        with self.assertRaises(ValueError):
            predict_forest(weighted, training)
        for invalid in (0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                create_forest(5, positive_weight=invalid)

    def test_select_from_complete_validation_grid(self):
        #### Select the best mean AP and resolve exact ties without accessing test predictions.
        scores = pd.DataFrame(product(WEIGHTS, LEAVES, range(1, 4)), columns=[
            "positive_weight", "min_samples_leaf", "validation_fold"])
        scores["average_precision"] = .2
        self.assertEqual([tuple(row.iloc[:2]) for row in select_settings(scores)], [(1, 10), (1, 10)])
        scores.loc[scores.positive_weight.isin([2, 4]), "average_precision"] = .3
        self.assertEqual([tuple(row.iloc[:2]) for row in select_settings(scores)], [(1, 10), (2, 10)])
        with self.assertRaises(ValueError):
            select_settings(scores.iloc[1:])

    def test_curve_respects_ties_and_agrees_with_average_precision(self):
        #### A tied score group must be selected whole even when recall exceeds the target.
        labels = np.array([1, 0, 1, 1, 0])
        probabilities = np.array([.9, .8, .8, .8, .1])
        metrics = curve_metrics(labels, probabilities)
        self.assertEqual(metrics["achieved_recall"], 1)
        self.assertEqual(metrics["precision_at_half_recall"], .75)
        self.assertEqual(metrics["true_positives"], 3)
        self.assertEqual(metrics["predicted_positives"], 4)
        self.assertAlmostEqual(metrics["average_precision"], average_precision_score(labels, probabilities))
        self.assertTrue(np.isnan(curve_metrics(np.zeros(5), probabilities)["average_precision"]))

    def test_identical_predictions_have_zero_paired_differences(self):
        #### Repeated participant selections enter both strategies with identical multiplicity.
        frame = pd.DataFrame({"id": [1, 1, 2, 2], protocol.TARGET: [1, 0, 0, 1],
                              "probability": [.35, .6, .3, .7]})
        groups = dict.fromkeys(product(STRATEGIES, INPUT_SETS), frame)
        draws = pd.DataFrame({"replicate": [1, 2], "participant_draw": ["[1, 1]", "[1, 2]"]})
        differences = paired_draws(groups, draws)
        self.assertEqual(len(differences), 6)
        self.assertTrue(differences.drop(columns=["replicate", "input_set"]).eq(0).all().all())
