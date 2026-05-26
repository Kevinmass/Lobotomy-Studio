"""
Tests for Sprint 4: ModelRegistry extensions, LoRAManager, EmbeddingManager.
"""

import pytest

from core.config import PipelineType
from core.models.embeddings import EmbeddingManager
from core.models.loader import ModelLoader
from core.models.lora import LoRAManager
from core.models.registry import ModelRegistry


class TestModelRegistryExtended:
    """Test new ModelRegistry methods from Sprint 4."""

    def test_list_available_returns_extended_info(self) -> None:
        registry = ModelRegistry()
        available = registry.list_available()
        assert len(available) >= 5
        for entry in available:
            assert "id" in entry
            assert "repo_id" in entry
            assert "pipeline_type" in entry
            assert "description" in entry
            assert "tags" in entry
            assert "recommended_loras" in entry
            assert "recommended_embeddings" in entry

    def test_get_model_catalog(self) -> None:
        registry = ModelRegistry()
        catalog = registry.get_model_catalog("sd-turbo")
        assert isinstance(catalog, dict)
        assert "description" in catalog

    def test_get_model_catalog_unknown(self) -> None:
        registry = ModelRegistry()
        catalog = registry.get_model_catalog("nonexistent-model")
        assert catalog == {}

    def test_get_recommended_loras(self) -> None:
        registry = ModelRegistry()
        loras = registry.get_recommended_loras("sd-turbo")
        assert isinstance(loras, list)

    def test_get_recommended_loras_none(self) -> None:
        registry = ModelRegistry()
        loras = registry.get_recommended_loras("sd-inpainting")
        assert loras == []

    def test_get_recommended_embeddings(self) -> None:
        registry = ModelRegistry()
        embs = registry.get_recommended_embeddings("sd-1.5")
        assert isinstance(embs, list)


class TestLoRAManager:
    """Test LoRAManager initialization and API."""

    def test_initialization(self) -> None:
        manager = LoRAManager()
        assert manager is not None

    def test_clear_all(self) -> None:
        manager = LoRAManager()
        manager.clear_all()

    def test_resolve_lora_path_local(self) -> None:
        manager = LoRAManager()
        result = manager._resolve_lora_path("/nonexistent/lora.safetensors")
        assert result == "/nonexistent/lora.safetensors"

    def test_resolve_lora_path_repo_id(self) -> None:
        manager = LoRAManager()
        result = manager._resolve_lora_path("latent-consistency/lcm-lora-sd")
        assert result == "latent-consistency/lcm-lora-sd"

    def test_get_loaded_loras_empty(self) -> None:
        manager = LoRAManager()
        loras = manager.get_loaded_loras(object())
        assert loras == []


class TestEmbeddingManager:
    """Test EmbeddingManager initialization and API."""

    def test_initialization(self) -> None:
        manager = EmbeddingManager()
        assert manager is not None

    def test_clear_all(self) -> None:
        manager = EmbeddingManager()
        manager.clear_all()

    def test_get_loaded_tokens_empty(self) -> None:
        manager = EmbeddingManager()
        tokens = manager.get_loaded_tokens(object())
        assert tokens == []

    def test_resolve_embedding_path_local(self) -> None:
        manager = EmbeddingManager()
        result = manager._resolve_embedding_path("/nonexistent/embedding.pt")
        assert result == "/nonexistent/embedding.pt"


class TestModelLoaderExtended:
    """Test ModelLoader new LoRA/embedding properties."""

    def test_lora_manager_property(self) -> None:
        loader = ModelLoader()
        manager = loader.lora_manager
        assert isinstance(manager, LoRAManager)

    def test_embedding_manager_property(self) -> None:
        loader = ModelLoader()
        manager = loader.embedding_manager
        assert isinstance(manager, EmbeddingManager)

    def test_lora_manager_is_singleton(self) -> None:
        loader = ModelLoader()
        assert loader.lora_manager is loader.lora_manager

    def test_embedding_manager_is_singleton(self) -> None:
        loader = ModelLoader()
        assert loader.embedding_manager is loader.embedding_manager