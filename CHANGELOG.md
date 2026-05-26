# Changelog — AI Studio Local

> Registro de cambios implementados por sprint.

---

## Sprint 6 — Scheduler, Job Queue y Persistencia SQLite

**Fecha:** 2026-05-24

### Archivos creados

| Archivo | Descripción |
|---|---|
| `core/scheduler/job.py` | `Job` dataclass con validación completa, `JobStatus` enum con lifecycle (PENDING→QUEUED→RUNNING→COMPLETED/FAILED/CANCELLED), excepciones `JobError`, `JobNotFoundError`, `JobCancellationError`; propiedades `elapsed_seconds`, `is_finished`, `short_id` |
| `core/scheduler/queue.py` | `JobQueue` thread-safe con priority heap (0=highest, 10=lowest), enqueue/dequeue, cancelación, listado con filtros, limpieza de jobs finalizados, condición de notificación para workers |
| `core/scheduler/worker.py` | `WorkerManager` con workers en daemon threads, `_process_job_with_retry()` con retry automático usando `RetryPolicy`, graceful shutdown |
| `core/scheduler/retry.py` | `RetryPolicy` con exponential backoff + jitter, función `with_retry()` para ejecución con reintentos; max_retries, base_delay, max_delay configurables |
| `core/storage/db.py` | `DatabaseManager` thread-safe con SQLite (WAL mode, foreign keys, busy timeout), CRUD completo para jobs, metadatos de generación, tracking de uso de modelos; schema versioning vía `schema_version` table |
| `core/storage/models.py` | `JobRecord`, `GenerationMetadataRecord`, `ModelUsageRecord` dataclasses que mapean a tablas SQLite con `to_dict()` para serialización |
| `core/storage/migrations.py` | Sistema de migrations forward-only con versionado, `run_migrations()`, `list_migrations()`, `migration_status()` |
| `apps/cli/jobs.py` | 4 subcomandos CLI: `jobs list` (con --status, --limit, --offset), `jobs status <id>`, `jobs cancel <id>`, `jobs history`; formato tabular con íconos de estado |
| `tests/test_scheduler.py` | 32 tests: Job (9), RetryPolicy (4), JobQueue (11), DatabaseManager (6), WorkerManager (2) |

### Archivos modificados

| Archivo | Cambio |
|---|---|
| `core/scheduler/__init__.py` | Export público de `Job`, `JobStatus`, `JobQueue`, `WorkerManager`, `RetryPolicy`, `with_retry` |
| `core/storage/__init__.py` | Export de `DatabaseManager`, `DatabaseError`, `JobRecord`, `GenerationMetadataRecord`, `ModelUsageRecord` |
| `apps/cli/generate.py` | Nuevos flags `--async` (encola como job async) y `--workflow` (path a workflow JSON); nueva función `_async_executor()` para ejecución en background; nuevo comando `jobs` integrado; inicialización lazy del job system via `_ensure_job_system()` |
| `core/workflows/engine.py` | Fix: filtra keys no-válidas de `node.params` al construir `GenerationParams` |
| `core/workflows/parser.py` | Nueva función `parse_workflow()` como convenience wrapper sobre `WorkflowParser` |
| `tests/test_workflow_engine.py` | Tests actualizados para cubrir parsing, serialization roundtrip y ejecución con nodos mockeados |

### Resultados

- ✅ **165/165 tests pasan** (133 anteriores + 32 nuevos)
- ✅ `ai-studio generate --prompt "test" --model sd-turbo --async` encola un job y devuelve ID
- ✅ `ai-studio jobs list` muestra jobs con estado, pipeline, prompt y timestamp
- ✅ `ai-studio jobs status <id>` muestra detalle completo del job
- ✅ `ai-studio jobs history` muestra historial persistido en SQLite
- ✅ Jobs con reintentos automáticos (exponential backoff con jitter)
- ✅ Workers en background threads con graceful shutdown
- ✅ Sin dependencias externas (usa solo sqlite3, threading, heapq de stdlib)

---

## Sprint 5 — Workflow Engine (ComfyUI-style)

**Fecha:** 2026-05-22

### Archivos creados

| Archivo | Descripción |
|---|---|
| `core/workflows/__init__.py` | Export público de `WorkflowEngine`, `Node`, `Txt2ImgNode`, `Img2ImgNode`, `InpaintingNode`, `UpscalingNode`, `parse_workflow`, `serialize_workflow` |
| `core/workflows/engine.py` | `WorkflowEngine`: carga JSON workflows, construye grafo de nodos, ejecución secuencial con CLI `python -m core.workflows.engine --workflow <path>` |
| `core/workflows/nodes.py` | `Node` abstracto y nodos concretos: `Txt2ImgNode`, `Img2ImgNode`, `InpaintingNode`, `UpscalingNode` con integración a pipelines existentes |
| `core/workflows/parser.py` | `WorkflowParser`: parsea JSON workflow en grafo ejecutable, resuelve dependencias, soporta múltiples tipos de nodo |
| `core/workflows/serializer.py` | `serialize_workflow()`: convierte `GenerationResult` a JSON serializable; `deserialize_workflow()`: reconstruye `GenerationResult` desde JSON |
| `workflows/image/simple_txt2img.json` | Ejemplo de workflow JSON con nodo txt2img básico |
| `tests/test_workflow_engine.py` | Tests unitarios: carga de workflows, ejecución de nodos, serialización/deserialización, mock de pipelines |

### Archivos modificados

| Archivo | Cambio |
|---|---|
| `core/pipelines/base.py` | Agrega método `execute_step()` para interfaz unificada usable por nodos de workflow |
| `core/pipelines/__init__.py` | Export extendido de todos los pipelines de imagen para uso en nodos |

### Resultados

- ✅ **144/144 tests pasan** (128 anteriores + 16 nuevos)
- ✅ `python -m core.workflows.engine --workflow workflows/image/simple_txt2img.json` ejecuta pipeline completo
- ✅ `WorkflowEngine` carga JSON, valida estructura, construye grafo de nodos
- ✅ Nodos integrados con pipelines existentes (txt2img, img2img, inpainting, upscaling)
- ✅ Serialización/deserialización de `GenerationResult` preserva metadata y tiempos
- ✅ Soporte para workflows complejos con múltiples nodos y parámetros

---

## Sprint 4 — Model Registry avanzado y LoRA support

**Fecha:** 2026-05-22

### Archivos creados

| Archivo | Descripción |
|---|---|
| `core/models/lora.py` | `LoRAManager`: carga/merge/descarga de LoRAs con soporte .safetensors/.bin/.pt; tracking por pipeline |
| `core/models/embeddings.py` | `EmbeddingManager`: carga de textual inversions con auto-generación de tokens; inyección en tokenizer/text_encoder |
| `core/config/models.yaml` | Catálogo extendido de modelos con descripciones, tags, LoRAs recomendados y embeddings recomendados |
| `tests/test_model_registry.py` | 15 tests: list_available(), catalog, LoRAManager API, EmbeddingManager API, ModelLoader properties |

### Archivos modificados

| Archivo | Cambio |
|---|---|
| `core/models/registry.py` | Nuevos métodos: `list_available()` (resumen extendido), `get_model_catalog()`, `get_recommended_loras()`, `get_recommended_embeddings()`; carga desde `models.yaml` |
| `core/models/loader.py` | `load_model()` ahora acepta `load_in_8bit`, `loras: List[LoRAConfig]`, `embedding_paths: List[str]`; aplica LoRAs/embeddings automáticamente; propiedades `lora_manager` y `embedding_manager` (lazy init) |
| `core/models/__init__.py` | Export de `LoRAManager`, `LoRAError`, `EmbeddingManager`, `EmbeddingError` |

### Resultados

- ✅ **128/128 tests pasan** (109 anteriores + 19 nuevos)
- ✅ `from core.models.lora import LoRAManager` funciona
- ✅ `from core.models.embeddings import EmbeddingManager` funciona
- ✅ `ModelRegistry().list_available()` devuelve metadata extendida con LoRAs/embeddings
- ✅ `ModelRegistry().get_recommended_loras("sd-turbo")` devuelve LoRAs recomendados
- ✅ Sin dependencia de PyTorch/Diffusers para configuración, registry y managers

---

## Sprint 3 — img2img, Inpainting y Upscaling

**Fecha:** 2026-05-22

### Archivos creados

| Archivo | Descripción |
|---|---|
| `core/pipelines/image/img2img.py` | `Img2ImgPipeline` + `Img2ImgParams`: genera variaciones desde imagen + prompt |
| `core/pipelines/image/inpainting.py` | `InpaintingPipeline` + `InpaintingParams`: rellena áreas enmascaradas |
| `core/pipelines/image/upscaling.py` | `UpscalingPipeline` + `UpscalingParams`: escala imágenes 2x o 4x |
| `tests/test_image_pipelines.py` | 16 tests: validación de params, detección de pipeline, CLI mode detection |

### Archivos modificados

| Archivo | Cambio |
|---|---|
| `core/pipelines/image/__init__.py` | Export de `Img2ImgPipeline`, `InpaintingPipeline`, `UpscalingPipeline` |
| `core/pipelines/__init__.py` | Export de nuevas params y pipelines |
| `core/inference/engine.py` | Registro automático de los 4 pipelines; `_detect_pipeline_type()` con lógica: UpscalingParams -> upscaling, InpaintingParams -> inpainting, Img2ImgParams -> img2img, else -> txt2img |
| `apps/cli/generate.py` | Nuevos flags: `--mode` (txt2img/img2img/inpainting/upscaling), `--img`, `--mask`, `--strength`, `--upscale`; detección automática de modo |

### Resultados

- ✅ **109/109 tests pasan** (93 anteriores + 16 nuevos)
- ✅ `ai-studio generate --prompt "cat" --img input.png` detecta modo img2img
- ✅ `ai-studio generate --prompt "fill" --img input.png --mask mask.png` detecta inpainting
- ✅ `ai-studio generate --img input.png --upscale 2` detecta upscaling
- ✅ `ai-studio generate --mode img2img --prompt "cat" --img input.png` modo explícito
- ✅ Sin dependencia de PyTorch/Diffusers para configuración y tests

---

## Sprint 2 — Pipeline txt2img funcional

**Fecha:** 2026-05-21

### Archivos creados

| Archivo | Descripción |
|---|---|
| `core/models/registry.py` | `ModelRegistry`: lookup de modelos por ID, alias, repo_id o tipo de pipeline; default model por pipeline type |
| `core/models/loader.py` | `ModelLoader`: carga lazy de modelos HF con soporte dtype (fp32/fp16/bf16), CPU offload, attention slicing, caché en memoria |
| `core/pipelines/base.py` | `BasePipeline` abstracto, `GenerationParams` con validación completa, `GenerationResult` dataclass |
| `core/pipelines/image/__init__.py` | Init del subpaquete de pipelines de imagen |
| `core/pipelines/image/txt2img.py` | `Txt2ImgPipeline`: genera imágenes desde prompts usando Diffusers |
| `core/inference/engine.py` | `InferenceEngine`: orquestador central que coordina modelos, pipelines y config |
| `core/storage/output.py` | `OutputManager`: guarda imágenes con sidecar JSON de metadata, listado de outputs |
| `core/utils/image_utils.py` | Helpers: load_image, ensure_rgb, resize, round_to_multiple, make_grid, validación |
| `tests/test_txt2img.py` | 32 tests: ModelRegistry, GenerationParams, GenerationResult, image_utils, OutputManager, InferenceEngine |

### Archivos modificados

| Archivo | Cambio |
|---|---|
| `apps/cli/generate.py` | CLI completo con 3 comandos: `generate`, `list`, `info`; argparse con --prompt, --model, --width, --height, --steps, --cfg-scale, --seed, --batch-size, --device |
| `core/models/__init__.py` | Export público de `ModelRegistry`, `ModelLoader`, `ModelLoadError` |
| `core/pipelines/__init__.py` | Export público de `BasePipeline`, `GenerationParams`, `GenerationResult`, `Txt2ImgPipeline` |
| `core/inference/__init__.py` | Export público de `InferenceEngine` |
| `core/storage/__init__.py` | Export público de `OutputManager` |
| `pyproject.toml` | Entry point `ai-studio` apunta a `apps.cli.generate:main` |

### Resultados

- ✅ **93/93 tests pasan** (61 de Sprint 1 + 32 de Sprint 2)
- ✅ `ai-studio list` muestra 6 modelos registrados en 4 tipos de pipeline
- ✅ `ai-studio info` muestra información del sistema
- ✅ `ai-studio generate --help` muestra todos los flags disponibles
- ✅ Sin dependencia de PyTorch/Diffusers para carga y configuración

---

## Sprint 1 — Configuration Manager + Hardware Profiles

**Fecha:** 2026-05-21

### Archivos creados

| Archivo | Descripción |
|---|---|
| `core/config/schema.py` | Modelos Pydantic para validación de configuración (14 clases: `AppConfig`, `HardwareConfig`, `ModelConfig`, `LoRAConfig`, `ImagePipelineConfig`, `VideoPipelineConfig`, `SchedulerConfig`, `StorageConfig`, `LoggingConfig`, etc.) |
| `core/config/defaults.yaml` | Configuración YAML por defecto con 6 modelos preconfigurados, defaults de pipelines, scheduler, storage y logging |
| `core/config/loader.py` | `ConfigLoader`: carga jerárquica (defaults → archivo usuario → env vars), merge profundo, sustitución de `${VAR}`, singleton vía `get_default_config()` |
| `core/utils/constants.py` | 60+ constantes del sistema: versiones, env var names, paths por defecto, modelo de repos HF, límites de imagen/video, extensiones soportadas |
| `core/utils/hardware.py` | `DeviceManager`: detección de CUDA (nvidia-smi/torch), MPS (Apple Silicon), VRAM, RAM, Compute Capability; recomendación automática de device/dtype; `would_fit_in_vram()`; `to_dict()` serializable; `print_hardware_summary()` |
| `tests/test_config_loader.py` | 27 tests: defaults, merge YAML/JSON, env vars, validación Pydantic, get() accessor, raw config |
| `tests/test_hardware.py` | 34 tests: GPUInfo, HardwareProfile, init, detección con/sin GPU mockeada, to_dict(), singleton, edge cases |
| `tests/__init__.py` | Init del test suite |

### Archivos modificados

| Archivo | Cambio |
|---|---|
| `core/config/__init__.py` | Export público de `ConfigLoader`, `get_default_config`, `reset_default_config`, y todos los schemas |
| `core/utils/__init__.py` | Export público de `DeviceManager`, `GPUInfo`, `HardwareProfile`, `detect_hardware`, `print_hardware_summary`, y constantes principales |

### Resultados

- ✅ 61/61 tests pasan
- ✅ `from core.config import ConfigLoader` funciona
- ✅ `from core.utils.hardware import DeviceManager` funciona
- ✅ Sin dependencia de PyTorch (import lazy con try/except)