import json
import logging
from typing import Any, Dict, List, Optional, Type

from .nodes import Node
from .parser import parse_workflow
from core.pipelines.base import BasePipeline, GenerationParams, GenerationResult

logger = logging.getLogger(__name__)

class WorkflowEngine:
    def __init__(self, workflow_path: str):
        self.workflow_path = workflow_path
        self.nodes: List[Node] = []
        self.graph: Dict[str, Any] = {}
        self._load_workflow()

    def _load_workflow(self) -> None:
        with open(self.workflow_path, 'r') as f:
            self.graph = json.load(f)
        self._build_nodes()

    def _build_nodes(self) -> None:
        for node_id, node_config in self.graph['nodes'].items():
            node_class = self._get_node_class(node_config['type'])
            self.nodes.append(node_class(node_config))

    def _get_node_class(self, node_type: str) -> Type[Node]:
        # Implement node type mapping here
        if node_type == 'txt2img':
            from .nodes import Txt2ImgNode
            return Txt2ImgNode
        elif node_type == 'img2img':
            from .nodes import Img2ImgNode
            return Img2ImgNode
        elif node_type == 'inpainting':
            from .nodes import InpaintingNode
            return InpaintingNode
        elif node_type == 'upscaling':
            from .nodes import UpscalingNode
            return UpscalingNode
        else:
            raise ValueError(f'Unknown node type: {node_type}')

    def execute(self) -> GenerationResult:
        result = GenerationResult()
        for node in self.nodes:
            # Filter out non-parameter keys from the node config
            node_params = {
                k: v for k, v in node.params.items()
                if k in GenerationParams.__dataclass_fields__
            }
            params = GenerationParams(**node_params)
            params.validate()
            node_result = node.execute(params)
            result.images.extend(node_result.images)
            result.metadata.update(node_result.metadata)
        return result

if __name__ == '__main__':
    import sys
    from .serializer import serialize_workflow

    if len(sys.argv) != 2:
        print('Usage: python -m core.workflows.engine --workflow <path>')
        sys.exit(1)

    workflow_path = sys.argv[1]
    engine = WorkflowEngine(workflow_path)
    result = engine.execute()
    print(json.dumps(serialize_workflow(result), indent=2))