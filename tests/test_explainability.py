"""
Unit tests for explainability helpers.
"""

import unittest
from src.explainability import get_feature_importance_ranking, explain_prediction_heuristic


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


if __name__ == "__main__":
    unittest.main()
