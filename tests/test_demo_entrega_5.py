"""
Automated Validation Tests for Delivery 5 Demo Pack & Orchestration CLI (Issue #33)
===================================================================================
Verifies:
- Curated sample pack presence, manifest integrity, and CV/YOLO topology accuracy (6x10, 6x12, 6x24, 1x1)
- End-to-end execution of scripts/demo_entrega_5.py --no-docker --simulate-failover
- Zero lost modules (completed_modules == total_modules) across leader failover and report generation
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "node2_worker"))

from cv_engine import evaluate_module  # noqa: E402


class TestDelivery5Demo(unittest.TestCase):
    def setUp(self) -> None:
        self.pack_dir = ROOT_DIR / "fixtures" / "demo_sample_pack"
        self.manifest_path = self.pack_dir / "manifest.json"
        self.demo_script = ROOT_DIR / "scripts" / "demo_entrega_5.py"
        self.runbook_doc = ROOT_DIR / "docs" / "roteiro_demonstracao_entrega_5.md"

    def test_sample_pack_and_runbook_files_exist(self):
        self.assertTrue(self.runbook_doc.is_file(), "Delivery 5 runbook markdown missing.")
        self.assertTrue(self.demo_script.is_file(), "Delivery 5 demo CLI script missing.")
        self.assertTrue(self.manifest_path.is_file(), "Sample pack manifest.json missing.")
        self.assertTrue((self.pack_dir / "README.md").is_file(), "Sample pack README.md missing.")

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["samples"]), 5)
        for item in manifest["samples"]:
            img_file = self.pack_dir / item["filename"]
            self.assertTrue(img_file.is_file(), f"Missing sample image: {img_file}")

    def test_sample_pack_cv_yolo_topologies_and_active_learning_sample(self):
        expected = [
            ("01_module_6x10_pass.png", 6, 10, "PASS"),
            ("02_module_6x12_fail_multicrack.png", 6, 12, "FAIL"),
            ("03_module_6x10_tilted.png", 6, 10, "PASS"),
            ("04_module_6x24_halfcut_fail.png", 6, 24, "FAIL"),
            ("05_cell_active_learning_borderline.png", 1, 1, None),
        ]
        for fname, exp_r, exp_c, exp_status in expected:
            with self.subTest(sample=fname):
                raw = (self.pack_dir / fname).read_bytes()
                res = evaluate_module(raw, filename=fname, use_yolo=True)
                self.assertEqual(res.rows, exp_r)
                self.assertEqual(res.cols, exp_c)
                if exp_status is not None:
                    self.assertEqual(res.status, exp_status)
                if fname == "05_cell_active_learning_borderline.png":
                    conf = float(res.cells[0].confidence)
                    self.assertGreaterEqual(conf, 0.50)
                    self.assertLessEqual(conf, 0.75)

    def test_demo_script_no_docker_failover_zero_loss(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(self.demo_script),
                    "--no-docker",
                    "--simulate-failover",
                    "--output-dir",
                    tmpdir,
                ],
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"demo_entrega_5.py failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            report_file = Path(tmpdir) / "demo_report.json"
            self.assertTrue(report_file.is_file(), "demo_report.json was not generated.")
            report = json.loads(report_file.read_text(encoding="utf-8"))
            self.assertEqual(report.get("overall_status"), "PASS")
            self.assertTrue(report["correlation_id"].startswith("corr-demo5-"))
            act4 = report["acts"]["act_4_failover"]
            self.assertEqual(act4["completed_modules"], act4["total_modules"])
            self.assertEqual(act4["lost_modules"], 0)
            self.assertEqual(act4["new_leader"], "worker-2")
            act5 = report["acts"]["act_5_persistence"]
            self.assertGreaterEqual(int(act5["restored_history_total"]), 5)

    def test_make_unique_png_bytes_preserves_pixels_with_distinct_hash(self):
        from scripts.demo_entrega_5 import _make_unique_png_bytes

        raw = (self.pack_dir / "01_module_6x10_pass.png").read_bytes()
        u1 = _make_unique_png_bytes(raw, "run-1")
        u2 = _make_unique_png_bytes(raw, "run-2")

        h0 = hashlib.sha256(raw).hexdigest()
        h1 = hashlib.sha256(u1).hexdigest()
        h2 = hashlib.sha256(u2).hexdigest()
        self.assertNotEqual(h0, h1)
        self.assertNotEqual(h1, h2)

        img0 = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        img1 = cv2.imdecode(np.frombuffer(u1, np.uint8), cv2.IMREAD_UNCHANGED)
        img2 = cv2.imdecode(np.frombuffer(u2, np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(img1)
        self.assertIsNotNone(img2)
        self.assertTrue(np.array_equal(img0, img1))
        self.assertTrue(np.array_equal(img0, img2))

    def test_docker_failover_always_restarts_killed_container_on_poll_timeout(self):
        from scripts import demo_entrega_5

        docker_calls = []

        def fake_docker(args):
            docker_calls.append(list(args))
            return (0, "ok", "")

        def fake_resp(status_code, payload):
            r = MagicMock()
            r.status_code = status_code
            r.text = json.dumps(payload)
            r.json.return_value = payload
            return r

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def request(self, method, path, **kwargs):
                if path.startswith("/api/v1/health/detailed"):
                    return fake_resp(200, {"status": "healthy"})
                if path.startswith("/api/v1/cluster/status"):
                    leader = "worker-2" if ["kill", "luminapv-node2-worker-1"] in docker_calls else "worker-1"
                    return fake_resp(200, {"leader_id": leader, "term": 2 if leader == "worker-2" else 1, "total_nodes": 2, "inflight_tasks": 1})
                if path == "/api/auth/login":
                    return fake_resp(200, {"access_token": "tok-adm"})
                if path == "/api/auth/me":
                    return fake_resp(200, {"user_id": "u1", "email": "op@luminapv.local", "role": "admin"})
                if path == "/api/auth/register":
                    return fake_resp(201, {"access_token": "tok-op"})
                if path.startswith("/api/v1/cluster/election"):
                    return fake_resp(403, {"detail": "forbidden"})
                if path == "/api/v1/analyze/bulk":
                    return fake_resp(202, {"batch_id": "b-docker-1"})
                if path.startswith("/api/v1/ai/active-learning/queue"):
                    return fake_resp(200, {"pending_count": 0, "items": []})
                return fake_resp(200, {})

            def close(self):
                pass

        act3_done = {
            "batch_id": "b-docker-1",
            "total_modules": 5,
            "completed_modules": 5,
            "failed_modules": 0,
            "status": "COMPLETED",
            "modules": [
                {"filename": f, "rows": 6, "cols": 10, "total_cells": 60, "defective_cells_count": 0, "module_damage_percentage": 0.0, "status": "PASS", "cells": []}
                for f in demo_entrega_5.DEFAULT_SAMPLE_FILES
            ],
        }

        poll_calls = {"count": 0}

        def fake_poll(client, batch_id, headers, timeout_s=120.0):
            poll_calls["count"] += 1
            if poll_calls["count"] == 1:
                return act3_done
            raise TimeoutError("Simulated polling timeout during failover")

        with tempfile.TemporaryDirectory() as tmpdir:
            args = demo_entrega_5.parse_args(["--simulate-failover", "--output-dir", tmpdir])
            with (
                patch.object(demo_entrega_5, "HttpClusterClient", _FakeClient),
                patch.object(demo_entrega_5, "_run_docker_command", side_effect=fake_docker),
                patch.object(demo_entrega_5, "_poll_batch_http", side_effect=fake_poll),
                patch.object(demo_entrega_5.time, "sleep", return_value=None),
            ):
                with self.assertRaises(TimeoutError):
                    demo_entrega_5.run_demo(args)

        self.assertIn(["kill", "luminapv-node2-worker-1"], docker_calls)
        self.assertIn(["start", "luminapv-node2-worker-1"], docker_calls)

    def test_active_learning_curation_transition_and_404_fallback(self):
        from scripts import demo_entrega_5

        def fake_resp(status_code, payload):
            r = MagicMock()
            r.status_code = status_code
            r.text = json.dumps(payload)
            r.json.return_value = payload
            return r

        for review_status_code in (200, 404):
            with self.subTest(review_status_code=review_status_code):
                reviewed_items = []

                class _FakeAlClient:
                    def __init__(self, *args, **kwargs):
                        pass

                    def request(self, method, path, **kwargs):
                        if path.startswith("/api/v1/health/detailed"):
                            return fake_resp(200, {"status": "healthy"})
                        if path.startswith("/api/v1/cluster/status"):
                            return fake_resp(200, {"leader_id": "worker-1", "term": 1, "total_nodes": 2})
                        if path == "/api/auth/login":
                            return fake_resp(200, {"access_token": "tok-adm"})
                        if path == "/api/auth/me":
                            return fake_resp(200, {"user_id": "u1", "email": "op@luminapv.local", "role": "admin"})
                        if path == "/api/auth/register":
                            return fake_resp(201, {"access_token": "tok-op"})
                        if path.startswith("/api/v1/cluster/election"):
                            return fake_resp(403, {"detail": "forbidden"})
                        if path == "/api/v1/analyze/bulk":
                            return fake_resp(202, {"batch_id": "b-al-1"})
                        if path.startswith("/api/v1/ai/active-learning/queue") and "review_status=pending" in path:
                            return fake_resp(200, {"pending_count": 1, "items": [{"sample_id": "al-samp-1"}]})
                        if path == "/api/v1/ai/active-learning/review":
                            if review_status_code == 200:
                                reviewed_items.append({"sample_id": "al-samp-1", "review_status": "reviewed"})
                                return fake_resp(200, {"status": "reviewed"})
                            return fake_resp(404, {"detail": "Not Found"})
                        if path.startswith("/api/v1/ai/active-learning/queue") and "review_status=reviewed" in path:
                            return fake_resp(200, {"reviewed_count": len(reviewed_items), "items": reviewed_items})
                        if path == "/api/v1/user/history/sync":
                            return fake_resp(200, {"status": "ok"})
                        if path == "/api/auth/logout":
                            return fake_resp(200, {"status": "logged_out"})
                        if path.startswith("/api/v1/user/history"):
                            return fake_resp(200, {"total": 5, "items": []})
                        if path.startswith("/api/v1/logs/recent"):
                            return fake_resp(200, {"total": 2, "items": []})
                        return fake_resp(200, {})

                    def close(self):
                        pass

                act_done = {
                    "batch_id": "b-al-1",
                    "total_modules": 5,
                    "completed_modules": 5,
                    "failed_modules": 0,
                    "status": "COMPLETED",
                    "modules": [
                        {"filename": f, "rows": 6, "cols": 10, "total_cells": 60, "defective_cells_count": 0, "module_damage_percentage": 0.0, "status": "PASS", "cells": []}
                        for f in demo_entrega_5.DEFAULT_SAMPLE_FILES
                    ],
                }
                act4_done = {**act_done, "total_modules": 6, "completed_modules": 6}
                polls = iter([act_done, act4_done])

                with tempfile.TemporaryDirectory() as tmpdir:
                    args = demo_entrega_5.parse_args(["--output-dir", tmpdir])
                    with (
                        patch.object(demo_entrega_5, "HttpClusterClient", _FakeAlClient),
                        patch.object(demo_entrega_5, "_poll_batch_http", side_effect=lambda *a, **kw: next(polls)),
                    ):
                        rep = demo_entrega_5.run_demo(args)

                self.assertEqual(rep["overall_status"], "PASS")
                al = rep["acts"]["act_3_inspection"]["active_learning"]
                if review_status_code == 200:
                    self.assertEqual(al["review_status"], "reviewed")
                    self.assertTrue(al["verified_transition"])
                else:
                    self.assertEqual(al["review_status"], "pending_issue_49_pr57")
                    self.assertFalse(al["verified_transition"])


if __name__ == "__main__":
    unittest.main()
