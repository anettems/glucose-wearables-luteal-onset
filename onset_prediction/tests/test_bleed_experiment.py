#### Check prior-day diary timing, trained replacement and exact pairing with saved forecasts.
#### Synthetic records exercise missing reports, calendar gaps, different participants and labels.

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onset_prediction import protocol
from onset_prediction.bleed_experiment import compare_to_saved
from onset_prediction.bleed_features import BLEED_FEATURE, START_DAY, add_bleed_feature, bleed_starts
from onset_prediction.forest import fit_forest
from onset_prediction.logistic import fit_logistic, input_matrix
from onset_prediction.metrics import METRICS


class BleedExperimentTests(unittest.TestCase):
    #### Test the opt-in predictor and the paired comparison at their normal entry points.

    def test_starts_respect_calendar_day_and_flow_reports(self):
        #### Do not use a record edge, missing report, gap, repeated flow or spotting as a start.
        diary = pd.DataFrame([
            (1, 2022, 1, "Light"), (1, 2022, 2, "Not at all"), (1, 2022, 4, "Heavy"),
            (1, 2022, 5, None), (1, 2022, 6, "Light"), (1, 2022, 7, "Spotting / Very Light"),
            (1, 2022, 8, "Light"), (1, 2022, 9, "Very Heavy"), (1, 2022, 11, "Not at all"),
            (1, 2022, 12, "Somewhat Light"), (2, 2022, 1, "Light"),
        ], columns=protocol.KEY + ["flow_volume"])
        starts = bleed_starts(diary.sample(frac=1, random_state=20261020))
        self.assertEqual(starts[START_DAY].tolist(), [8, 12])

        #### Before today's diary can be used, the elapsed days must still refer to an earlier start.
        keys = pd.DataFrame([(1, 2022, 8), (1, 2022, 9), (1, 2022, 12), (1, 2022, 14), (2, 2022, 14)],
                            columns=protocol.KEY)
        joined = add_bleed_feature(keys, starts)
        self.assertTrue(joined[protocol.KEY].equals(keys))
        np.testing.assert_array_equal(joined[BLEED_FEATURE], [np.nan, 1, 4, 2, np.nan])

    def test_missing_bleed_feature_uses_only_training_median(self):
        #### Keep the default sensor models and fit matching medians across augmented configurations.
        training = pd.DataFrame({"id": [1, 1, 2, 2], "study_interval": 2022, "day_in_study": [1, 2, 1, 2],
                                 protocol.TARGET: [0, 1, 1, 0], BLEED_FEATURE: [9, 15, np.nan, 21]})
        for name in protocol.feature_columns("combined"):
            training[name] = [1, 2, 3, 4]
        testing = training.assign(id=training.id + 2, **{BLEED_FEATURE: [np.nan, 90, 95, 100]})
        self.assertNotIn(BLEED_FEATURE, fit_logistic(training, "combined", 1).columns)
        self.assertNotIn(BLEED_FEATURE, fit_forest(training, "combined", 5).columns)
        for name in ("glucose", "wearable", "combined"):
            for fit, setting in ((fit_logistic, 1), (fit_forest, 5)):
                fitted = fit(training, name, setting, include_bleed=True)
                self.assertEqual(fitted.columns, protocol.feature_columns(name) + [BLEED_FEATURE])
                self.assertEqual(fitted.medians[BLEED_FEATURE], 15)
                matrix = input_matrix(testing, fitted.columns, fitted.medians)
                np.testing.assert_array_equal(matrix[:, -1], [15, 90, 95, 100])

    def test_comparison_rejects_different_keys_and_pairs_metric_draws(self):
        #### Score aligned daily predictions and subtract each bootstrap replicate from its match.
        before = pd.DataFrame({"id": [1, 2], "study_interval": 2022, "day_in_study": 1,
                               protocol.TARGET: [1, 0], "probability": [.2, .6], "test_fold": [1, 2],
                               "model_family": "logistic_regression", "input_set": "wearable"})
        after = before.assign(probability=[.8, .2])
        columns = [f"wearable_{metric}" for metric in METRICS]
        before_draws = pd.DataFrame([[.3, .4, .5], [.5, .3, .2]], columns=columns).assign(replicate=[1, 2])
        after_draws = before_draws.copy()
        after_draws[columns] += .1
        scores = compare_to_saved(before, after.iloc[::-1], before_draws, after_draws)
        self.assertEqual(scores.set_index("metric").loc["average_precision", "difference"], .5)
        np.testing.assert_allclose(scores[["ci_lower", "ci_upper"]], .1)
        with self.assertRaisesRegex(ValueError, "identical keys"):
            compare_to_saved(before, after.assign(test_fold=[2, 1]), before_draws, after_draws)
        with self.assertRaisesRegex(ValueError, "identical keys"):
            compare_to_saved(before, after, before_draws, after_draws.iloc[::-1])


if __name__ == "__main__":
    unittest.main()
