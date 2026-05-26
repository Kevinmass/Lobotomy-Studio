"""
AI Studio Local — Core Module.

Plataforma modular de generación local de imágenes y video con IA.
Este paquete contiene las abstracciones base y lógica compartida:

- config:      Carga y validación de configuración (YAML/JSON)
- pipelines:   Pipelines de generación de imagen y video
- models:      Registry, loader y gestión de modelos
- inference:   Motor de inferencia y ejecución
- scheduler:   Cola de trabajos y workers
- storage:     Persistencia SQLite y gestión de outputs
- utils:       Utilidades: hardware, image, video, logging
"""