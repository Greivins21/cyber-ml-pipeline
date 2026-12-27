import importlib.util
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LogisticRegression

from src import eda, modeling


class TestSharedPipeline(unittest.TestCase):
    def test_clean_removes_duplicates_constants_infs_and_conflicts(self):
        raw = pl.DataFrame(
            {
                "file_path": ["a", "b", "c", "d", "e", "f"],
                "const": [1, 1, 1, 1, 1, 1],
                "x": [1.0, 1.0, 2.0, 2.0, float("inf"), 3.0],
                "label": [0, 0, 0, 1, 1, 1],
            }
        )
        cleaned, report = eda.clean(raw, drop=["file_path"])

        self.assertEqual(cleaned.columns, ["x", "label"])
        self.assertEqual(report["constant columns"], 1)
        self.assertEqual(report["rows with missing"], 1)
        self.assertEqual(report["duplicate rows"], 1)
        self.assertEqual(report["conflicting labels"], 2)
        self.assertEqual(cleaned.height, 2)

    def test_split_and_correlated_columns(self):
        df = pl.DataFrame(
            {
                "a": [float(i) for i in range(100)],
                "a_copy": [float(i) * 2.0 for i in range(100)],
                "b": [float((i * 7) % 13) for i in range(100)],
                "label": [i % 2 for i in range(100)],
            }
        )
        train, validation, test = modeling.split(df, seed=42)

        self.assertEqual((train.height, validation.height, test.height), (70, 15, 15))
        self.assertEqual(modeling.correlated_columns(train, limit=0.95), ["a_copy"])

    def test_select_alert_threshold_meets_min_recall(self):
        X = pd.DataFrame({"signal": list(range(40))})
        y = np.array([0] * 20 + [1] * 20)
        model = LogisticRegression(random_state=42).fit(X, y)

        threshold, precision = modeling.select_alert_threshold(model, X, y, min_recall=0.90)
        scores = modeling.score_with_threshold(model, X, y, threshold=threshold)

        self.assertGreaterEqual(scores["recall"], 0.90)
        self.assertGreater(precision, 0.0)


@unittest.skipUnless(
    importlib.util.find_spec("fastapi") and importlib.util.find_spec("mlflow"),
    "fastapi and mlflow are required for API tests",
)
class TestScoringApi(unittest.TestCase):
    def test_health_and_score_intelligence_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            previous_uri = os.environ.get("MLFLOW_TRACKING_URI")
            os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{tmpdir}/mlflow.db"
            try:
                from fastapi import HTTPException
                from src import api
            finally:
                if previous_uri is None:
                    os.environ.pop("MLFLOW_TRACKING_URI", None)
                else:
                    os.environ["MLFLOW_TRACKING_URI"] = previous_uri

            class FakeModel:
                def predict_proba(self, frame):
                    return np.array([[0.15, 0.85]])

            details = SimpleNamespace(
                signature=SimpleNamespace(
                    inputs=SimpleNamespace(input_names=lambda: ["f1", "f2"])
                ),
                metadata={"alert_threshold": 0.3795},
            )

            previous = dict(api.best_models)
            try:
                api.best_models["phishing"] = (FakeModel(), details)

                self.assertIn("phishing", api.health()["loaded_domains"])

                result = api.score("phishing", {"f1": 1.0, "f2": 2.0})
                self.assertTrue(result["alert"])
                self.assertEqual(result["confidence"], "high")
                self.assertEqual(result["recommended_action"], "quarantine_email")
                self.assertIn("T1566.001", result["mitre_attack"])

                with self.assertRaises(HTTPException) as missing:
                    api.score("phishing", {"f1": 1.0})
                self.assertEqual(missing.exception.status_code, 422)

                with self.assertRaises(HTTPException) as nan_err:
                    api.score("phishing", {"f1": float("nan"), "f2": 2.0})
                self.assertEqual(nan_err.exception.status_code, 422)

                with self.assertRaises(HTTPException) as unknown:
                    api.score("unknown", {"f1": 1.0})
                self.assertEqual(unknown.exception.status_code, 404)
            finally:
                api.best_models.clear()
                api.best_models.update(previous)


if __name__ == "__main__":
    unittest.main()
