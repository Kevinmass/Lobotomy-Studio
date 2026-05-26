# Plan de Implementación — AI Studio Local

> Generado a partir del README.md y ROADMAP.md
> Diseñado para trabajar con agente de código asistiendo cada sprint de forma autocontenida

---

## Estructura general de cada sprint

Cada sprint sigue esta plantilla:
- **Objetivo concreto**: qué se entrega al final
- **Alcance exacto de archivos**: qué archivos se crean/modifican
- **Dependencias externas**: qué sprints anteriores se necesitan
- **Estimación de tokens**: cuánto contexto ocupará aproximadamente
- **Criterio de éxito**: cómo se verifica que funciona

---

## Sprint 0 — Fundación del proyecto (estructura inicial)

**Objetivo**: Crear la estructura de directorios vacía, configuraciones de proyecto, entorno virtual funcional y archivos base.

**Archivos a crear** (~15 archivos):
```
ai-studio/
├── pyproject.toml
├── setup.cfg
├── .gitignore
├── .env.example
├── requirements/
│   ├── base.txt
│   ├── dev.txt
│   └── gpu.txt
├── docker/
│   └── Dockerfile
├── core/
│   ├── __init__.py
│   ├── config/__init__.py
│   ├── pipelines/__init__.py
│   ├── models/__init__.py
│   ├── inference/__init__.py
│   ├── scheduler/__init__.py
│   ├── storage/__init__.py
│   └── utils/__init__.py
├── apps/cli/__init__.py
├── scripts/setup_env.sh
└── README.md (actualizar)
```

**Dependencias**: Ninguna (es el punto de partida)
**Tokens estimados**: ~8K-12K
**Criterio de éxito**: `pip install -e .` funciona, estructura de directorios creada, `python -c "import core"` no falla.

---

## Sprint 1 — Configuration Manager y Hardware Profiles

**Objetivo**: Sistema de carga de configuración desde YAML/JSON + detección de hardware (CPU/GPU, VRAM, CUDA disponible).

**Archivos a crear/modificar** (~8 archivos):
```
core/
├── config/
│   ├── __init__.py
│   ├── loader.py          ← ConfigLoader: YAML/JSON loader con validación
│   ├── schema.py          ← Schema definition con Pydantic
│   └── defaults.yaml      ← Config por defecto
├── utils/
│   ├── __init__.py
│   ├── hardware.py        ← DeviceManager: detecta GPU, VRAM, CUDA
│   └── constants.py
tests/
├── test_config_loader.py
└── test_hardware.py
```

**Dependencias**: Sprint 0
**Tokens estimados**: ~15K-20K
**Criterio de éxito**: `python -c "from core.config import ConfigLoader; c = ConfigLoader(); print(c.config)"` imprime la config. `python -c "from core.utils.hardware import DeviceManager; print(DeviceManager.detect())"` muestra GPU/CPU info.

**NOTA**: En este sprint NO se instala PyTorch todavía. Solo detección lógica (try/except al importar torch).

---

## Sprint 2 — Primer pipeline txt2img funcional

**Objetivo**: Pipeline end-to-end que recibe un prompt y genera una imagen localmente usando Diffusers + PyTorch.

**Archivos a crear/modificar** (~12 archivos):
```
core/
├── models/
│   ├── __init__.py
│   ├── registry.py        ← ModelRegistry: mapea nombre → clase/model_id de HF
│   └── loader.py          ← ModelLoader: descarga, cachea, carga el modelo
├── pipelines/
│   ├── __init__.py
│   ├── base.py            ← BasePipeline abstracta
│   └── image/
│       ├── __init__.py
│       └── txt2img.py     ← Txt2ImgPipeline: prompt → imagen
├── inference/
│   ├── __init__.py
│   └── engine.py          ← InferenceEngine: orquesta model + pipeline
├── storage/
│   ├── __init__.py
│   └── output.py          ← OutputManager: guarda imagen con metadata (JSON sidecar)
├── utils/
│   └── image_utils.py     ← helpers: resize, save, format check
apps/
├── cli/
│   ├── __init__.py
│   └── generate.py        ← CLI: `ai-studio generate --prompt "..." --model sd-turbo`
tests/
└── test_txt2img.py
outputs/
└── images/.gitkeep
```

**Dependencias**: Sprint 1 (usa ConfigLoader y DeviceManager)
**Tokens estimados**: ~30K-35K
**Criterio de éxito**: `python -m apps.cli.generate --prompt "a cat" --model stabilityai/sd-turbo` genera una imagen en `outputs/images/` con sidecar JSON de metadata.

---

## Sprint 3 — img2img, Inpainting y Upscaling

**Objetivo**: Extender el sistema de pipelines para soportar img2img, inpainting y upscaling.

**Archivos a crear/modificar** (~7 archivos):
```
core/pipelines/image/
├── __init__.py            ← actualizar
├── txt2img.py             ← refactor menor
├── img2img.py             ← nuevo: recibe prompt + imagen inicial
├── inpainting.py          ← nuevo: recibe prompt + imagen + máscara
└── upscaling.py           ← nuevo: recibe imagen, escala 2x/4x
apps/cli/
├── __init__.py            ← actualizar
└── generate.py            ← extender CLI con flags --img, --mask, --upscale
tests/
└── test_image_pipelines.py
```

**Dependencias**: Sprint 2
**Tokens estimados**: ~15K-20K
**Criterio de éxito**: Los 4 pipelines funcionan desde CLI. Ejemplo: `ai-studio generate --prompt "..." --img input.png --mode img2img`

---

## Sprint 4 — Model Registry avanzado y LoRA support

**Objetivo**: Sistema completo de registro de modelos con soporte para LoRA, embeddings, cuantización y swapping dinámico.

**Archivos a crear/modificar** (~10 archivos):
```
core/models/
├── __init__.py            ← actualizar
├── registry.py            ← refactor mayor: soporte para LoRA, embeddings, quantize
├── loader.py              ← refactor: load con opciones (fp16, cpu offload, attn slices)
├── lora.py                ← nuevo: LoRARegistry, carga y merge de LoRAs
└── embeddings.py          ← nuevo: carga de textual inversions / embeddings
core/config/
├── __init__.py
├── defaults.yaml          ← actualizar: sección models, loras, embeddings
└── models.yaml            ← nuevo: catálogo de modelos preconfigurados
tests/
└── test_model_registry.py
```

**Dependencias**: Sprint 2 (usa ModelLoader existente)
**Tokens estimados**: ~20K-25K
**Criterio de éxito**: `python -c "from core.models.registry import ModelRegistry; r = ModelRegistry(); r.list_available()"` lista modelos. Se puede cargar un modelo con LoRA aplicado: `--lora "my-lora.safetensors"`

---

## Sprint 5 — Workflow Engine (ComfyUI-style)

**Objetivo**: Motor de workflows que permite definir pipelines como grafos de nodos en JSON y ejecutarlos secuencialmente.

**Archivos a crear/modificar** (~10 archivos):
```
core/workflows/
├── __init__.py
├── engine.py              ← WorkflowEngine: recibe grafo JSON, lo ejecuta nodo por nodo
├── nodes.py               ← definición de tipos de nodo: Txt2ImgNode, Img2ImgNode, etc.
├── parser.py              ← parsea JSON workflow → grafo ejecutable
└── serializer.py          ← exporta workflow ejecutado a JSON con metadata
core/pipelines/
├── __init__.py            ← actualizar
└── base.py                ← refactor para integrarse con nodos
workflows/
├── image/
│   ├── simple_txt2img.json
│   ├── img2img_upscale.json
│   └── inpainting_workflow.json
tests/
└── test_workflow_engine.py
```

**Dependencias**: Sprint 3 (necesita todos los pipelines de imagen)
**Tokens estimados**: ~25K-30K
**Criterio de éxito**: `python -m core.workflows.engine --workflow workflows/image/simple_txt2img.json` ejecuta el pipeline completo y genera output.

---

## Sprint 6 — Scheduler, Job Queue y Persistencia SQLite

**Objetivo**: Sistema de colas de trabajos con persistencia en SQLite, reintentos, y logging de métricas.

**Archivos a crear/modificar** (~12 archivos):
```
core/
├── scheduler/
│   ├── __init__.py
│   ├── queue.py           ← JobQueue (FIFO, prioridades)
│   ├── worker.py          ← WorkerManager (procesa jobs en background)
│   ├── job.py             ← Job dataclass: id, status, prompt, modelo, resultado
│   └── retry.py           ← RetryPolicy: reintentos con backoff
├── storage/
│   ├── __init__.py
│   ├── db.py              ← SQLite: init, schema, CRUD
│   ├── models.py          ← ORM simple con dataclasses
│   └── migrations.py      ← schema versioning
├── config/
│   └── defaults.yaml      ← actualizar: scheduler config
apps/cli/
├── __init__.py            ← actualizar
├── generate.py            ← refactor: integrar con job queue
└── jobs.py                ← nuevo: `ai-studio jobs list`, `ai-studio jobs status`
tests/
└── test_scheduler.py
```

**Dependencias**: Sprint 2 (necesita pipelines funcionales para encolar trabajos)
**Tokens estimados**: ~25K-30K
**Criterio de éxito**: `ai-studio generate --prompt "test" --async` encola un job. `ai-studio jobs list` muestra el estado. SQLite tiene el historial persistido.

---

## Sprint 7 — Video IA (AnimateDiff / text-to-video)

**Objetivo**: Pipeline funcional de generación de video local con AnimateDiff o modelo similar.

**Archivos a crear/modificar** (~8 archivos):
```
core/
├── models/
│   └── registry.py        ← actualizar: agregar modelos de video
├── pipelines/
│   ├── __init__.py
│   └── video/
│       ├── __init__.py
│       ├── text_to_video.py    ← T2V pipeline
│       ├── image_to_video.py   ← I2V pipeline
│       └── frame_interp.py     ← Frame interpolation
├── utils/
│   └── video_utils.py     ← helpers: ffmpeg wrapper, frame extraction, GIF export
├── config/
│   └── defaults.yaml      ← actualizar: video config
apps/cli/
├── __init__.py            ← actualizar
└── generate.py            ← extender: `--mode video`
outputs/
└── videos/.gitkeep
tests/
└── test_video_pipelines.py
```

**Dependencias**: Sprint 2 (usa ModelLoader y config), ideal tener Sprint 5 (workflows)
**Tokens estimados**: ~25K-30K
**Criterio de éxito**: `ai-studio generate --prompt "waves crashing" --mode video --model "stabilityai/stable-video-diffusion-img2vid"` genera un video corto en `outputs/videos/`.

---

## Sprint 8 — FastAPI Backend

**Objetivo**: API REST con FastAPI que expone toda la funcionalidad del core como endpoints.

**Archivos a crear/modificar** (~10 archivos):
```
apps/
├── api/
│   ├── __init__.py
│   ├── main.py            ← FastAPI app, router registration
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── generate.py    ← POST /generate (txt2img, img2img, video)
│   │   ├── models.py      ← GET /models, GET /models/{id}
│   │   ├── jobs.py        ← GET /jobs, GET /jobs/{id}
│   │   └── workflows.py   ← POST /workflows/run
│   ├── schemas.py         ← Pydantic request/response models
│   └── deps.py            ← dependency injection para core services
docker/
├── Dockerfile              ← actualizar
└── docker-compose.yml      ← nuevo: API + optional worker
tests/
└── test_api.py
```

**Dependencias**: Sprints 2-6 (todo el core debe estar funcional)
**Tokens estimados**: ~20K-25K
**Criterio de éxito**: `uvicorn apps.api.main:app` arranca. `curl -X POST localhost:8000/generate -H "Content-Type: application/json" -d '{"prompt":"cat","model":"sd-turbo"}'` devuelve job ID.

---

## Sprint 9 — Frontend React + Tauri (MVP)

**Objetivo**: Aplicación de escritorio funcional con React + Tauri que se conecta al backend FastAPI.

**Archivos a crear** (~25 archivos):
```
apps/
├── desktop/
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── index.html
│   ├── src-tauri/
│   │   ├── Cargo.toml
│   │   ├── tauri.conf.json
│   │   └── src/main.rs
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── components/
│       │   ├── Generator.tsx       ← formulario prompt + parámetros
│       │   ├── Gallery.tsx         ← galería de outputs
│       │   ├── ModelSelector.tsx   ← dropdown de modelos
│       │   ├── JobQueue.tsx        ← cola de trabajos en tiempo real
│       │   └── WorkflowCanvas.tsx  ← editor de workflows visual (básico)
│       ├── hooks/
│       │   ├── useApi.ts
│       │   └── useJobs.ts
│       ├── services/
│       │   └── api.ts
│       └── styles/
│           └── App.css
```

**Dependencias**: Sprint 8 (API funcionando)
**Tokens estimados**: ~30K-35K
**Criterio de éxito**: `cd apps/desktop && npm run tauri dev` abre la ventana de escritorio, se conecta al backend, permite generar imágenes desde la UI.

---

## Sprint 10 — Agentes IA internos (Prompt Enhancer, Optimizer)

**Objetivo**: Agregar agentes que corren localmente (Ollama/DeepSeek) para mejorar prompts, recomendar workflows y optimizar parámetros.

**Archivos a crear/modificar** (~8 archivos):
```
core/
├── agents/
│   ├── __init__.py
│   ├── base.py                   ← BaseAgent abstracto
│   ├── prompt_enhancer.py        ← mejora prompts usando LLM local
│   ├── workflow_recommender.py   ← sugiere workflow según VRAM/modelo/task
│   ├── auto_optimizer.py         ← ajusta steps, CFG, resolución
│   └── metadata_analyzer.py      ← analiza outputs y da feedback
├── config/
│   └── defaults.yaml             ← actualizar: agents config
apps/
├── cli/
│   └── generate.py               ← extender: flag --enhance-prompt
├── api/
│   └── routes/
│       ├── __init__.py
│       └── agents.py             ← nuevo: POST /agents/enhance, POST /agents/optimize
tests/
└── test_agents.py
```

**Dependencias**: Sprint 8 (API), tener Ollama instalado con un modelo de código
**Tokens estimados**: ~20K-25K
**Criterio de éxito**: `ai-studio generate --prompt "a dog" --enhance-prompt` envía el prompt al LLM local, recibe versión mejorada, genera imagen con esa versión mejorada.

---

## Sprint 11 — LoRA Training y Ecosistema Avanzado

**Objetivo**: Pipeline de fine-tuning LoRA local + storyboard pipelines + sync audio.

**Archivos a crear/modificar** (~10 archivos):
```
core/
├── training/
│   ├── __init__.py
│   ├── lora_trainer.py     ← LoRA fine-tuning con dataset propio
│   ├── dataset.py          ← preparación de dataset (imágenes + captions)
│   └── scheduler.py        ← training schedule con checkpoints
├── pipelines/
│   └── video/
│       ├── storyboard.py   ← secuencia de imágenes → video narrativo
│       └── audio_sync.py   ← lip sync / audio-driven animation
├── config/
│   └── training.yaml       ← config de training
apps/
├── cli/
│   └── train.py            ← nuevo: `ai-studio train --dataset ./photos --model base-model`
tests/
└── test_training.py
```

**Dependencias**: Sprint 7 (video pipelines), Sprint 4 (LoRA loading)
**Tokens estimados**: ~30K-35K
**Criterio de éxito**: `ai-studio train --dataset ./my_photos --model stable-diffusion-xl --output ./lora-output` entrena un LoRA en SDXL. Luego `ai-studio generate --prompt "my_style cat" --lora ./lora-output` usa el LoRA.

---

## Diagrama de dependencias entre sprints

```
Sprint 0 (fundación)
   ↓
Sprint 1 (config + hardware)
   ↓
Sprint 2 (txt2img) ──────────────────────┐
   ↓                                     ↓
Sprint 3 (img2img + inpainting)      Sprint 4 (LoRA+registry)
   ↓                                     ↓
Sprint 5 (workflow engine) ──────────── Sprint 4 feeds a Sprint 11
   ↓
Sprint 6 (scheduler + SQLite)
   ↓
Sprint 7 (video) ───────────────────────┐
   ↓                                     ↓
Sprint 8 (FastAPI API)               Sprint 11 (LoRA training + avanzado)
   ↓
Sprint 9 (React + Tauri frontend)
   ↓
Sprint 10 (Agentes IA internos)
```

---

## Reglas para ejecutar cada sprint con el agente

1. **Un sprint a la vez**. No mezclar archivos de sprints futuros.
2. **Cada sprint comienza con**: `read_file` de los archivos existentes que va a modificar (si es una continuación).
3. **Cada sprint termina con**: un criterio de éxito verificable desde CLI.
4. **Si un sprint excede ~35K tokens de código nuevo**, dividirlo en 2 sub-sprints.
5. **Los tests se escriben en el mismo sprint** que el código que prueban.
6. **No instalar dependencias globales** — todo va en `requirements/` o `pyproject.toml` con versiones fijas.