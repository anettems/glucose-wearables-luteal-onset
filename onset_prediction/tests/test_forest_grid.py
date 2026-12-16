#### Check the broader forest grid and the matched-sensitivity comparison on small cohorts.
#### Cover validation selection, training-only preparation, discrete ROC jumps and paired draws.

from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onset_prediction import protocol
from onset_prediction.forest import fit_forest, predict_forest
from onset_prediction.forest_grid import (DEPTHS, LEAVES, METRICS, PARAMETERS, STRATEGIES,
                                          fit_candidate, matched_specificities, paired_draws,
                                          score_candidates, select_settings)
from onset_prediction.metrics import INPUT_SETS
from test_logistic import model_data


class ForestGridTests(unittest.TestCase):
    def test_selects_from_complete_validation_grid(self):
        #### Average fold AP equally and prefer larger leaves, then shallower depth, on ties.
        scores = pd.DataFrame(product(DEPTHS, LEAVES, range(1, 4)),
                              columns=PARAMETERS + ["validation_fold"])
        scores["average_precision"] = .2
        self.assertEqual([tuple(row[PARAMETERS]) for row in select_settings(scores)],
                         [(5, 10), (3, 20)])
        candidates = scores.max_depth.eq(5) & scores.min_samples_leaf.eq(1)
        scores.loc[candidates, "average_precision"] = [.4, .3, .2]
        self.assertEqual([tuple(row[PARAMETERS]) for row in select_settings(scores)],
                         [(5, 1), (5, 1)])
        with self.assertRaises(ValueError):
            select_settings(scores.iloc[1:])

    def test_reuses_training_preparation_for_both_grids(self):
        #### Reproduce a baseline fit and keep its medians with the broader estimator settings.
        training, assessment = model_data([1, 2, 3, 4]), model_data([5])
        name = "skin_temperature_c__deviation"
        training.loc[0, name] = np.nan
        baseline = fit_forest(training, "combined", 5)
        original = fit_candidate(training, "combined", 5, 5)
        broader = fit_candidate(training, "combined", 3, 20)
        self.assertEqual(broader.estimator.max_depth, 3)
        self.assertEqual(broader.estimator.min_samples_leaf, 20)
        self.assertIsNone(broader.estimator.class_weight)
        pd.testing.assert_series_equal(broader.medians, baseline.medians)
        np.testing.assert_array_equal(predict_forest(baseline, assessment),
                                      predict_forest(original, assessment))
        with self.assertRaises(ValueError):
            predict_forest(broader, training)

    def test_every_candidate_has_one_prediction_per_development_day(self):
        #### Match every prediction to the participant's saved validation fold.
        development = model_data(range(1, 7))
        assignments = pd.DataFrame({"id": range(1, 7), "validation_fold": [1, 2, 3] * 2})
        scores, predictions = score_candidates(development, assignments, "wearable")
        self.assertEqual(len(scores), 24)
        columns = protocol.KEY + [protocol.TARGET, "validation_fold"]
        expected = development.merge(assignments, on="id")[columns].sort_values(protocol.KEY)
        for _, frame in predictions.groupby(PARAMETERS):
            pd.testing.assert_frame_equal(frame[columns].sort_values(protocol.KEY).reset_index(drop=True),
                                          expected.reset_index(drop=True))

    def test_roc_uses_best_exact_point_and_interpolates_a_jump(self):
        #### Preserve the best point on a sensitivity plateau and match across tied scores.
        plateau = matched_specificities(np.array([1, 1, 0, 0]), [.9, .7, .8, .6])
        self.assertAlmostEqual(plateau[METRICS[0]], 1)
        self.assertAlmostEqual(plateau[METRICS[1]], .5)
        tied = matched_specificities(np.array([1, 0, 1, 1, 0, 1, 0, 0]),
                                     [.9, .9, .8, .8, .8, .7, .7, .6])
        self.assertAlmostEqual(tied[METRICS[0]], .625)
        self.assertAlmostEqual(tied[METRICS[1]], .525)
        self.assertTrue(np.isnan(matched_specificities(np.zeros(3), [.5, .6, .7])[METRICS[0]]))

    def test_bootstrap_repeats_participants_in_both_grids(self):
        #### Reuse every sampled participant and verify a non-zero paired difference.
        frame = pd.DataFrame({"id": [1, 1, 2, 2], protocol.TARGET: [1, 0, 1, 0],
                              "probability": [.35, .6, .7, .3]})
        better = frame.assign(probability=[.8, .6, .7, .3])
        groups = {(strategy, inputs): data for strategy, data in zip(STRATEGIES, [frame, better])
                  for inputs in INPUT_SETS}
        draws = pd.DataFrame({"replicate": [1, 2], "participant_draw": ["[1, 1]", "[1, 2]"]})
        differences = paired_draws(groups, draws)
        self.assertEqual(len(differences), 6)
        self.assertTrue(differences.loc[differences.replicate.eq(1), list(METRICS)].eq(1).all().all())
        self.assertTrue(differences.loc[differences.replicate.eq(2), METRICS[0]].eq(0).all())
