import os
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from src.api.inference import app


class Stub:
    n_features_in_ = 2

    def predict(self, x):
        return (x[:, 0] > .5).astype(int)

    def predict_proba(self, x):
        return np.column_stack((1-x[:, 0], x[:, 0]))


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        token = "test" * 10
        auth = patch.dict(os.environ, SECPIPEAI_API_TOKEN=token)
        auth.start()
        self.addCleanup(auth.stop)
        self.client.headers["Authorization"] = "Bearer " + token

    def test_auth(self):
        client = TestClient(app)
        self.assertEqual(client.get("/health").status_code, 200)
        for path in ("/models", "/docs", "/openapi.json"):
            self.assertEqual(client.get(path).status_code, 401)
        self.assertEqual(client.post("/detect").status_code, 401)
        with patch.dict(os.environ, SECPIPEAI_API_TOKEN=""):
            self.assertEqual(self.client.get("/models").status_code, 503)

    @patch("src.api.inference._load_model", return_value=Stub())
    def test_validation(self, load):
        for body in ({"features": [0, 1], "model_name": "unknown"},
                     {"features": ["private", 1]}, {"features": [1e100, 1]}):
            response = self.client.post("/detect", json=body)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("private", response.text)
        load.assert_not_called()
        invalid = self.client.post("/detect/batch", json={"flows": [[0, 1], [0]]})
        self.assertEqual(invalid.status_code, 422)

    @patch("src.api.inference._load_model", return_value=Stub())
    def test_batch(self, load):
        response = self.client.post("/detect/batch", json={"flows": [[0, 1], [1, 0]]})
        self.assertEqual(response.json()["attack_rate"], .5)
        self.assertEqual(response.headers["cache-control"], "no-store")
