from core.inference.engine import InferenceEngine
from core.config import get_default_config

config = get_default_config()
engine = InferenceEngine(config=config)
print('torch_available:', engine.model_loader._torch_available)
print('diffusers_available:', engine.model_loader._diffusers_available)
