"""Regression cases for predictions exported from the original fitted model."""

import json
from pathlib import Path
import unittest

import app


class PredictionRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.clf = app.load_model(
            Path(__file__).parent / "model_data" / "boston_housing_prediction.json.gz"
        )

    def test_existing_request_format_and_predictions(self):
        rows = [[0, 6.575, 296, 15.3, 396.9, 4.98], [1, 8.35, 300, 17.1, 375, 5.3]]
        features = ["CHAS", "RM", "TAX", "PTRATIO", "B", "LSTAT"]
        cases = [
            (rows[:1], [20.35373177134412]),
            (rows, [21.500491654632533, 17.410797403859657]),
        ]
        with app.app.test_client() as client:
            self.assertEqual(client.get("/").status_code, 200)
            for batch, expected in cases:
                payload = {
                    name: {str(i): row[j] for i, row in enumerate(batch)}
                    for j, name in enumerate(features)
                }
                response = client.post(
                    "/predict", data=json.dumps(payload), content_type="application/json"
                )
                self.assertEqual(response.status_code, 200)
                actual = response.get_json()["prediction"]
                self.assertEqual(len(actual), len(expected))
                for observed, reference in zip(actual, expected):
                    self.assertAlmostEqual(observed, reference, places=10)


if __name__ == "__main__":
    unittest.main()
