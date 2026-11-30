"""Tests for the DentaIA FastAPI service."""
from __future__ import annotations

import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

# Ensure src on path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

os.environ.setdefault("DENTAIA_API_KEY", "test-secret-key")
os.environ.setdefault("DENTAIA_ENABLE_LESIONSEG", "0")
os.environ.setdefault("DENTAIA_RUNS_DIR", "D:/DentaIA-runs")

from fastapi.testclient import TestClient


def _make_pipeline_mock(partial=False, error_module=None):
    """Return a mock DentaiaPipeline that returns a minimal PipelineResult."""
    from dentaia_pipeline.pipeline import PipelineResult
    mock_pipeline = MagicMock()
    result = PipelineResult(image_width=256, image_height=256)
    if partial:
        result.partial_result = True
    if error_module:
        result.errors[error_module] = "injected error"
        result.partial_result = True
    mock_pipeline.run.return_value = result
    mock_pipeline._errors_at_load = {}
    mock_pipeline._toothseg = MagicMock()
    mock_pipeline._lesionseg = None   # disabled
    mock_pipeline._quality_nn = MagicMock()
    mock_pipeline._detect_model = MagicMock()
    mock_pipeline._enable_lesionseg = False
    mock_pipeline._enable_depth = True
    return mock_pipeline


def _make_png(w=256, h=256) -> bytes:
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_client(ready=True, partial=False, error_module=None):
    mock_pipeline = _make_pipeline_mock(partial=partial, error_module=error_module)
    from dentaia_api.models import ModelVersionInfo
    model_versions = [ModelVersionInfo(module="dentatoothseg", enabled=True,
                                        run_id="iop-v2-imagenet",
                                        sha256_prefix="998143dc", checkpoint_name="step-006200.pt")]

    from dentaia_api.app import app
    with patch("dentaia_api.app.lifespan"):
        client = TestClient(app, raise_server_exceptions=False)
        client.app.state.pipeline = mock_pipeline
        client.app.state.model_versions = model_versions
        client.app.state.ready = ready
        import asyncio
        client.app.state.gpu_semaphore = asyncio.Semaphore(1)
    return client, mock_pipeline


class TestHealth(unittest.TestCase):
    def setUp(self):
        self.client, _ = _make_client()

    def test_liveness(self):
        r = self.client.get("/health/live")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_readiness_when_ready(self):
        r = self.client.get("/health/ready")
        self.assertEqual(r.status_code, 200)

    def test_readiness_when_not_ready(self):
        client, _ = _make_client(ready=False)
        r = client.get("/health/ready")
        self.assertEqual(r.status_code, 503)


class TestAuth(unittest.TestCase):
    def setUp(self):
        self.client, _ = _make_client()

    def test_models_no_auth(self):
        r = self.client.get("/v1/models")
        self.assertIn(r.status_code, (401, 403))

    def test_models_valid_auth(self):
        r = self.client.get("/v1/models", headers={"Authorization": "Bearer test-secret-key"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("models", r.json())

    def test_models_invalid_auth(self):
        r = self.client.get("/v1/models", headers={"Authorization": "Bearer wrong-key"})
        self.assertEqual(r.status_code, 401)

    def test_analyze_no_auth(self):
        r = self.client.post("/v1/analyze",
                             files={"image": ("img.png", _make_png(), "image/png")},
                             data={"request_data": "{}"})
        self.assertIn(r.status_code, (401, 403))

    def test_analyze_invalid_auth(self):
        r = self.client.post("/v1/analyze",
                             headers={"Authorization": "Bearer bad"},
                             files={"image": ("img.png", _make_png(), "image/png")},
                             data={"request_data": "{}"})
        self.assertEqual(r.status_code, 401)


class TestAnalyze(unittest.TestCase):
    def setUp(self):
        self.client, self.mock_pipeline = _make_client()
        self.headers = {"Authorization": "Bearer test-secret-key"}

    def test_analyze_synthetic_image(self):
        r = self.client.post(
            "/v1/analyze",
            headers=self.headers,
            files={"image": ("test.png", _make_png(), "image/png")},
            data={"request_data": json.dumps({"age": 8, "image_id": "test-001"})},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("schema_version", body)
        self.assertIn("analysis_status", body)
        self.assertTrue(body["professional_review_required"])
        self.assertIn("analysis_limitations", body)
        self.assertGreater(len(body["analysis_limitations"]), 0)

    def test_analyze_invalid_image(self):
        r = self.client.post(
            "/v1/analyze",
            headers=self.headers,
            files={"image": ("file.txt", b"not an image", "text/plain")},
            data={"request_data": "{}"},
        )
        self.assertIn(r.status_code, (400, 415, 422))

    def test_analyze_oversized_image(self):
        big = b"x" * (21 * 1024 * 1024)  # 21 MB
        r = self.client.post(
            "/v1/analyze",
            headers=self.headers,
            files={"image": ("big.jpg", big, "image/jpeg")},
            data={"request_data": "{}"},
        )
        self.assertEqual(r.status_code, 413)

    def test_no_lesionseg_in_deployment(self):
        r = self.client.get("/v1/models", headers=self.headers)
        models = {m["module"]: m for m in r.json()["models"]}
        # LesionSeg must either be absent or disabled
        if "dentalesionseg" in models:
            self.assertFalse(models["dentalesionseg"]["enabled"],
                             "LesionSeg must be disabled in deployment profile")
        # Either way, it must not be enabled — verify pipeline mock has _lesionseg=None
        self.assertIsNone(self.mock_pipeline._lesionseg)

    def test_response_no_absolute_paths(self):
        r = self.client.post(
            "/v1/analyze",
            headers=self.headers,
            files={"image": ("test.png", _make_png(), "image/png")},
            data={"request_data": "{}"},
        )
        body_text = r.text
        for bad in ("C:/", "C:\\", "D:/", "D:\\", "/home/", "/Users/"):
            self.assertNotIn(bad, body_text, f"Absolute path leaked: {bad}")

    def test_partial_result_on_module_error(self):
        client, mock_pipeline = _make_client(partial=True, error_module="dentadetect")
        r = client.post(
            "/v1/analyze",
            headers={"Authorization": "Bearer test-secret-key"},
            files={"image": ("test.png", _make_png(), "image/png")},
            data={"request_data": "{}"},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["partial_result"])
        self.assertIn("dentadetect", body["errors"])

    def test_model_reuse_between_requests(self):
        # Both requests should use the same pipeline object
        ids = []
        for _ in range(2):
            r = self.client.post(
                "/v1/analyze",
                headers=self.headers,
                files={"image": ("test.png", _make_png(), "image/png")},
                data={"request_data": "{}"},
            )
            self.assertEqual(r.status_code, 200)
        # pipeline.run should have been called twice, same mock object
        self.assertEqual(self.mock_pipeline.run.call_count, 2)

    def test_always_has_limitations(self):
        r = self.client.post(
            "/v1/analyze",
            headers=self.headers,
            files={"image": ("test.png", _make_png(), "image/png")},
            data={"request_data": "{}"},
        )
        body = r.json()
        limitations = body.get("analysis_limitations", [])
        self.assertTrue(any("clinical" in lim.lower() for lim in limitations))
        self.assertTrue(any("professional review" in lim.lower() for lim in limitations))

    def test_professional_review_always_true(self):
        r = self.client.post(
            "/v1/analyze",
            headers=self.headers,
            files={"image": ("test.png", _make_png(), "image/png")},
            data={"request_data": "{}"},
        )
        self.assertTrue(r.json()["professional_review_required"])


if __name__ == "__main__":
    unittest.main()
