"""
Tests for the FastAPI backend of AI Studio Local.

Tests are designed to work without PyTorch/Diffusers installed,
using mocked components where necessary.
"""

import json
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from apps.api.main import app
from apps.api.schemas import (
    CancelJobResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    JobInfo,
    JobListResponse,
    ModelInfo,
    ModelListResponse,
    WorkflowListResponse,
    WorkflowRunResponse,
)


class TestHealthEndpoint(unittest.TestCase):
    """Tests for GET /health."""

    def setUp(self):
        self.client = TestClient(app)

    def test_health_returns_200(self):
        """Test that health endpoint returns 200."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

    def test_health_has_required_fields(self):
        """Test that health response has all required fields."""
        response = self.client.get("/health")
        data = response.json()
        self.assertIn("status", data)
        self.assertIn("version", data)
        self.assertIn("pipelines", data)
        self.assertIn("models_count", data)
        self.assertEqual(data["status"], "ok")

    def test_health_version_matches(self):
        """Test that version is returned."""
        response = self.client.get("/health")
        data = response.json()
        self.assertEqual(data["version"], "0.1.0")

    def test_health_has_pipeline_list(self):
        """Test that pipelines list is present."""
        response = self.client.get("/health")
        data = response.json()
        self.assertIsInstance(data["pipelines"], list)
        self.assertIn("txt2img", data["pipelines"])
        self.assertIn("img2img", data["pipelines"])


class TestModelsEndpoint(unittest.TestCase):
    """Tests for GET /models."""

    def setUp(self):
        self.client = TestClient(app)

    def test_list_models_returns_200(self):
        """Test that listing models returns 200."""
        response = self.client.get("/models")
        self.assertEqual(response.status_code, 200)

    def test_list_models_has_models_field(self):
        """Test that response contains models list."""
        response = self.client.get("/models")
        data = response.json()
        self.assertIn("models", data)
        self.assertIn("total", data)

    def test_list_models_contains_known_models(self):
        """Test that known models are present."""
        response = self.client.get("/models")
        data = response.json()
        model_ids = [m["id"] for m in data["models"]]
        self.assertIn("sd-turbo", model_ids)
        self.assertIn("sdxl-turbo", model_ids)
        self.assertIn("sd-1.5", model_ids)

    def test_list_models_model_has_required_fields(self):
        """Test that each model has required fields."""
        response = self.client.get("/models")
        data = response.json()
        for model in data["models"]:
            self.assertIn("id", model)
            self.assertIn("repo_id", model)
            self.assertIn("pipeline_type", model)
            self.assertIn("default", model)

    def test_list_models_filter_by_pipeline(self):
        """Test filtering models by pipeline type."""
        response = self.client.get("/models?pipeline=txt2img")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        for model in data["models"]:
            self.assertEqual(model["pipeline_type"], "txt2img")

    def test_get_model_by_id(self):
        """Test getting a specific model by ID."""
        response = self.client.get("/models/sd-turbo")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["id"], "sd-turbo")
        self.assertEqual(data["repo_id"], "stabilityai/sd-turbo")

    def test_get_model_not_found(self):
        """Test that non-existent model returns 404."""
        response = self.client.get("/models/nonexistent-model")
        self.assertEqual(response.status_code, 404)

    def test_invalid_pipeline_filter(self):
        """Test that invalid pipeline filter returns 400."""
        response = self.client.get("/models?pipeline=invalid")
        self.assertEqual(response.status_code, 400)


class TestGenerateEndpoint(unittest.TestCase):
    """Tests for POST /generate."""

    def setUp(self):
        self.client = TestClient(app)

    def test_generate_async_returns_job_id(self):
        """Test that async generation queues a job and returns an ID."""
        response = self.client.post(
            "/generate",
            json={
                "prompt": "test cat",
                "model": "sd-turbo",
                "async_mode": True,
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("job_id", data)
        self.assertIn("status", data)
        self.assertEqual(data["status"], "queued")

    def test_generate_async_has_message(self):
        """Test that async response has a helpful message."""
        response = self.client.post(
            "/generate",
            json={
                "prompt": "test cat",
                "async_mode": True,
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("message", data)

    def test_generate_sync_no_torch_returns_503(self):
        """Test that sync generation without torch returns 503."""
        response = self.client.post(
            "/generate",
            json={
                "prompt": "test cat",
                "async_mode": False,
            },
        )
        # Without PyTorch, sync mode should fail gracefully
        self.assertEqual(response.status_code, 503)

    def test_generate_with_empty_prompt_returns_422(self):
        """Test that empty prompt returns validation error."""
        response = self.client.post(
            "/generate",
            json={
                "prompt": "",
                "async_mode": True,
            },
        )
        self.assertEqual(response.status_code, 422)


class TestJobsEndpoint(unittest.TestCase):
    """Tests for GET /jobs."""

    def setUp(self):
        self.client = TestClient(app)

    def test_list_jobs_returns_200(self):
        """Test that listing jobs returns 200."""
        response = self.client.get("/jobs")
        self.assertEqual(response.status_code, 200)

    def test_list_jobs_has_required_fields(self):
        """Test that job list response has required fields."""
        response = self.client.get("/jobs")
        data = response.json()
        self.assertIn("jobs", data)
        self.assertIn("total", data)

    def test_get_job_not_found(self):
        """Test that non-existent job returns 404."""
        response = self.client.get("/jobs/nonexistent-job-id")
        self.assertEqual(response.status_code, 404)


class TestWorkflowsEndpoint(unittest.TestCase):
    """Tests for workflow endpoints."""

    def setUp(self):
        self.client = TestClient(app)

    def test_list_workflow_examples_returns_200(self):
        """Test that listing workflow examples returns 200."""
        response = self.client.get("/workflows/examples")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("workflows", data)

    def test_run_workflow_nonexistent_file(self):
        """Test that running a non-existent workflow returns 400."""
        response = self.client.post(
            "/workflows/run",
            json={
                "workflow_path": "nonexistent/workflow.json",
                "async_mode": True,
            },
        )
        self.assertEqual(response.status_code, 400)


class TestOpenAPI(unittest.TestCase):
    """Tests for OpenAPI schema."""

    def setUp(self):
        self.client = TestClient(app)

    def test_docs_redirect(self):
        """Test that /docs returns Swagger UI."""
        response = self.client.get("/docs")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])

    def test_openapi_json(self):
        """Test that /openapi.json returns valid schema."""
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)

    def test_redoc_available(self):
        """Test that /redoc returns ReDoc UI."""
        response = self.client.get("/redoc")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])


class TestSchemaValidation(unittest.TestCase):
    """Tests for Pydantic schema validation."""

    def test_generate_request_valid(self):
        """Test that a valid GenerateRequest passes validation."""
        req = GenerateRequest(prompt="test cat")
        self.assertEqual(req.prompt, "test cat")
        self.assertEqual(req.model, "sd-turbo")
        self.assertEqual(req.width, 512)

    def test_generate_request_invalid_prompt(self):
        """Test that empty prompt raises validation error."""
        with self.assertRaises(Exception):
            GenerateRequest(prompt="")

    def test_generate_request_invalid_width(self):
        """Test that invalid width raises validation error."""
        with self.assertRaises(Exception):
            GenerateRequest(prompt="test", width=10)

    def test_generate_request_invalid_steps(self):
        """Test that invalid steps raises validation error."""
        with self.assertRaises(Exception):
            GenerateRequest(prompt="test", steps=0)

    def test_generate_request_async_default(self):
        """Test that async_mode defaults to False."""
        req = GenerateRequest(prompt="test")
        self.assertFalse(req.async_mode)

    def test_generate_request_custom_values(self):
        """Test that custom values are correctly stored."""
        req = GenerateRequest(
            prompt="test video",
            model="sdxl-turbo",
            width=1024,
            height=768,
            steps=50,
            batch_size=2,
            async_mode=True,
            num_frames=24,
            fps=12,
        )
        self.assertEqual(req.prompt, "test video")
        self.assertEqual(req.model, "sdxl-turbo")
        self.assertEqual(req.width, 1024)
        self.assertTrue(req.async_mode)
        self.assertEqual(req.num_frames, 24)
        self.assertEqual(req.fps, 12)

    def test_health_response_schema(self):
        """Test HealthResponse schema."""
        resp = HealthResponse(
            status="ok",
            version="0.1.0",
            pipelines=["txt2img", "img2img"],
            models_count=6,
        )
        self.assertEqual(resp.status, "ok")
        self.assertEqual(len(resp.pipelines), 2)

    def test_generate_response_schema(self):
        """Test GenerateResponse schema."""
        resp = GenerateResponse(
            status="completed",
            images=["output.png"],
            metadata={"prompt": "test"},
            elapsed_seconds=1.5,
            message="Done",
        )
        self.assertEqual(resp.status, "completed")
        self.assertEqual(len(resp.images), 1)
        self.assertEqual(resp.elapsed_seconds, 1.5)

    def test_model_info_schema(self):
        """Test ModelInfo schema."""
        info = ModelInfo(
            id="sd-turbo",
            repo_id="stabilityai/sd-turbo",
            pipeline_type="txt2img",
            default=True,
        )
        self.assertEqual(info.id, "sd-turbo")
        self.assertEqual(info.pipeline_type, "txt2img")
        self.assertTrue(info.default)

    def test_job_info_schema(self):
        """Test JobInfo schema."""
        info = JobInfo(
            id="abc-123",
            short_id="abc-123",
            status="queued",
            prompt="test cat",
            model_id="sd-turbo",
            pipeline_type="txt2img",
            created_at="2026-01-01T00:00:00",
        )
        self.assertEqual(info.status, "queued")
        self.assertEqual(info.short_id, "abc-123")

    def test_cancel_job_response_schema(self):
        """Test CancelJobResponse schema."""
        resp = CancelJobResponse(job_id="abc-123")
        self.assertEqual(resp.job_id, "abc-123")
        self.assertEqual(resp.status, "cancelled")


if __name__ == "__main__":
    unittest.main()