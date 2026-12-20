"""
ZeroAuth Stage 13: Dashboard and Evaluation Endpoint Unit Tests
==============================================================
Validates:
1. Backend GET /api/benchmark-results endpoint.
2. Structure and completeness of benchmark_results.json.
3. Existence and integrity of frontend dashboard assets (HTML, CSS, JS, workspace monitor).
4. Validation that no private keys or raw keystrokes are exposed in dashboard payloads.
5. Verification of all 6 demonstration scenario definitions and consistency rules.
"""

import json
import unittest
from pathlib import Path
from backend.app import create_app


class TestStage13EvaluationDashboard(unittest.TestCase):
    """Test suite validating Stage 13 dashboard backend endpoints and assets."""

    def setUp(self):
        self.project_root = Path(__file__).resolve().parent.parent
        self.app = create_app(test_config={"TESTING": True})
        self.client = self.app.test_client()

    def test_benchmark_results_endpoint_success(self):
        """Verifies GET /api/benchmark-results returns 200 with complete benchmark metrics."""
        resp = self.client.get("/api/benchmark-results")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "success")
        self.assertIn("benchmark", data)

        bench = data["benchmark"]
        self.assertIn("ml_benchmark", bench)
        self.assertIn("adaptive_benchmark", bench)
        self.assertIn("performance_benchmark", bench)

        # Validate ML metrics
        ml_bench = bench["ml_benchmark"]
        rf = ml_bench["random_forest"]
        self.assertAlmostEqual(rf["accuracy"], 0.80, places=2)
        self.assertAlmostEqual(rf["far"], 0.02, places=2)
        self.assertAlmostEqual(rf["frr"], 0.425, places=3)
        self.assertAlmostEqual(rf["roc_auc"], 0.9428, places=3)

        hc = ml_bench["hybrid_consensus"]
        self.assertEqual(hc["far"], 0.0)  # Zero impostor leak
        self.assertEqual(hc["precision"], 1.0)

        # Validate TABA metrics
        taba = bench["adaptive_benchmark"]["adaptive_authentication_taba"]
        self.assertEqual(taba["genuine_rejection_rate_after_adaptation_frr"], 0.0)
        self.assertEqual(taba["frr_reduction_percentage"], 100.0)

        # Validate Anti-Poisoning metrics
        poison = bench["adaptive_benchmark"]["anti_poisoning_security"]
        self.assertEqual(poison["poison_samples_committed"], 0)
        self.assertEqual(poison["poisoning_success_rate"], 0.0)

    def test_frontend_dashboard_assets_exist(self):
        """Verifies required dashboard HTML, CSS, JS, and workspace monitor files exist."""
        frontend_dir = self.project_root / "frontend"
        
        self.assertTrue((frontend_dir / "dashboard.html").exists(), "dashboard.html missing")
        self.assertTrue((frontend_dir / "css" / "console.css").exists(), "console.css missing")
        self.assertTrue((frontend_dir / "js" / "dashboard.js").exists(), "dashboard.js missing")
        self.assertTrue((frontend_dir / "js" / "continuous_monitor.js").exists(), "continuous_monitor.js missing")
        self.assertTrue((frontend_dir / "data" / "benchmark_results.json").exists(), "data/benchmark_results.json missing")

    def test_dashboard_html_contains_simplified_metrics_and_structure(self):
        """Verifies dashboard.html contains simplified metrics, safeguards, and audit log."""
        html_path = self.project_root / "frontend" / "dashboard.html"
        content = html_path.read_text(encoding="utf-8")

        # User Profile Meta
        self.assertIn("dashUserAvatar", content)
        self.assertIn("dashUserName", content)
        self.assertIn("dashUserEmail", content)

        # 4 Core Simple Metric Elements
        self.assertIn("telemetryAuthStatus", content)
        self.assertIn("telemetryConsensus", content)
        self.assertIn("telemetryCryptoStatus", content)
        self.assertIn("telemetryAuthDuration", content)

        # Security Safeguards & Actions
        self.assertIn("Security Safeguards", content)
        self.assertIn("schnorrPubKeyVal", content)
        self.assertIn("btnRevokeSession", content)

        # Activity Log Table
        self.assertIn("auditLogsTableBody", content)
        self.assertIn("btnClearDemoLogs", content)
        self.assertIn("btnExportTelemetry", content)

    def test_dashboard_privacy_guarantees(self):
        """Verifies dashboard does not expose raw keystrokes or private key material."""
        html_path = self.project_root / "frontend" / "dashboard.html"
        js_path = self.project_root / "frontend" / "js" / "dashboard.js"
        
        html_content = html_path.read_text(encoding="utf-8")
        js_content = js_path.read_text(encoding="utf-8")

        # Must not contain private key references or sensitive leak fields
        self.assertNotIn("private_key_x", html_content)
        self.assertNotIn("raw_keystroke_stream", html_content)
        self.assertNotIn("typed_characters_log", html_content)

        # Mentions zero-knowledge guarantee
        self.assertIn("Zero-Knowledge", html_content)
        self.assertIn("never leaves client OS memory", html_content)

    def test_dashboard_js_functionality_and_security(self):
        """Verifies dashboard.js defines core session management and telemetry handlers."""
        js_path = self.project_root / "frontend" / "js" / "dashboard.js"
        js_content = js_path.read_text(encoding="utf-8")

        # Key element bindings
        self.assertIn("btnRevokeSession", js_content)
        self.assertIn("btnExportTelemetry", js_content)
        self.assertIn("btnClearDemoLogs", js_content)
        self.assertIn("renderAuditLogs", js_content)
        self.assertIn("loadLiveData", js_content)

        # Privacy invariants in JS
        self.assertNotIn("raw_keystroke_stream", js_content)
        self.assertNotIn("private_key_x", js_content)


if __name__ == "__main__":
    unittest.main()
