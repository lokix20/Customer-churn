"""
Unit tests for explainability helpers.
"""

import unittest
import pandas as pd
from src.explainability import (
    get_feature_importance_ranking,
    explain_prediction_heuristic,
    explain_prediction_reasons,
)
from src.inference import ChurnPredictor


class _DummyModel:
    feature_importances_ = [0.1, 0.6, 0.3]


class TestExplainability(unittest.TestCase):
    def test_feature_importance_ranking_sorted(self):
        ranking = get_feature_importance_ranking(_DummyModel(), ["a", "b", "c"])
        self.assertEqual([item["feature"] for item in ranking], ["b", "c", "a"])
        self.assertAlmostEqual(ranking[0]["importance"], 0.6)

    def test_feature_importance_ranking_without_attribute(self):
        self.assertEqual(get_feature_importance_ranking(object(), ["a"]), [])

    def test_explain_prediction_heuristic_risk_and_protective(self):
        risk_factors = explain_prediction_heuristic({
            "Contract": "Month-to-month",
            "InternetService": "Fiber optic",
            "PaymentMethod": "Electronic check",
            "tenure": 2
        })
        self.assertTrue(any(f["direction"] == "RISK" for f in risk_factors))

        safe_factors = explain_prediction_heuristic({
            "Contract": "Two year",
            "TechSupport": "Yes",
            "OnlineSecurity": "Yes",
            "tenure": 48
        })
        self.assertTrue(any(f["direction"] == "PROTECTIVE" for f in safe_factors))

    def test_explain_prediction_reasons_splits_up_and_down_plain_labels(self):
        sample = {
            "tenure": 2,
            "MonthlyCharges": 98.5,
            "Contract": "Month-to-month",
            "InternetService": "Fiber optic",
            "TechSupport": "Yes",
            "OnlineSecurity": "No",
            "PaymentMethod": "Electronic check",
        }
        X_df = ChurnPredictor.build_feature_vector(sample)
        reasons = explain_prediction_reasons(sample, model=None, X_df=X_df)
        self.assertIn("pushing_up", reasons)
        self.assertIn("pushing_down", reasons)
        self.assertGreater(len(reasons["pushing_up"]), 0)
        self.assertGreater(len(reasons["pushing_down"]), 0)
        for item in reasons["pushing_up"]:
            self.assertGreater(item["impact"], 0)
            self.assertNotIn("_", item["label"])
        for item in reasons["pushing_down"]:
            self.assertLess(item["impact"], 0)
            self.assertNotIn("_", item["label"])


if __name__ == "__main__":
    unittest.main()
