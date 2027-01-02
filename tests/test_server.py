"""
Unit tests for HTTP API endpoints in src.server.
"""

import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from app import get_port
from src.config import DEFAULT_PORT
from src.server import ChurnPlatformHandler


class TestServerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), ChurnPlatformHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_health_endpoint(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health") as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(body["status"], "healthy")
        self.assertIn("model_loaded", body)

    def test_stats_endpoint(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/stats") as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(body["total_records"], 7043)
        self.assertGreaterEqual(len(body["personas"]), 3)

    def test_predict_endpoint(self):
        payload = json.dumps({
            "tenure": 2,
            "MonthlyCharges": 95.5,
            "Contract": "Month-to-month",
            "InternetService": "Fiber optic",
            "TechSupport": "No",
            "PaymentMethod": "Electronic check"
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read().decode("utf-8"))
        self.assertIn("churn_probability", body)
        self.assertIn("risk_tier", body)
        self.assertIn("clv", body)
        self.assertIn("recommendations", body)
        self.assertIn("explanation", body)
        self.assertIn("reasons", body)
        self.assertIn("pushing_up", body["reasons"])
        self.assertIn("pushing_down", body["reasons"])

    def test_predict_invalid_json_returns_400(self):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/predict",
            data=b"{not-json",
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)

    def test_predict_non_object_json_returns_400(self):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/predict",
            data=b"[1, 2, 3]",
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)

    def test_unknown_route_returns_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/unknown")
        self.assertEqual(ctx.exception.code, 404)

    def test_index_page_excludes_ml_concepts_section(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
        self.assertNotIn("view-concepts", html)
        self.assertNotIn("ML concepts", html)
        self.assertIn("Reasons pushing churn risk up", html)
        self.assertIn("Reasons pushing churn risk down", html)

    def test_app_get_port_uses_env_var_and_cli_arg(self):
        with patch.dict(os.environ, {"PORT": "10000"}, clear=False):
            self.assertEqual(get_port(["app.py"]), 10000)
            self.assertEqual(get_port(["app.py", "8080"]), 8080)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_port(["app.py"]), DEFAULT_PORT)

    def test_clean_predict_endpoint_valid(self):
        payload = json.dumps({
            "tenure": 2,
            "MonthlyCharges": 95.5,
            "TotalCharges": 191.0,
            "Contract": "Month-to-month",
            "InternetService": "Fiber optic",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read().decode("utf-8"))
        self.assertIn("churn_probability", body)
        self.assertIn("risk_tier", body)
        self.assertIn("clv", body)

    def test_clean_predict_endpoint_validation_error_returns_400(self):
        payload = json.dumps({
            "tenure": -1,
            "Contract": "Invalid",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)
        body = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertEqual(body["error"], "Invalid customer input")
        self.assertIn("tenure", body["details"])
        self.assertIn("MonthlyCharges", body["details"])
        self.assertIn("Contract", body["details"])


if __name__ == "__main__":
    unittest.main()
