import json
from typing import Any, Dict, List, Optional
from .nodes import Node


def parse_workflow(workflow_json: str) -> List[Node]:
    """Parse a workflow JSON string into a list of executable nodes.

    This is a convenience function that wraps ``WorkflowParser``.

    Args:
        workflow_json: JSON string representing the workflow graph.

    Returns:
        List of Node instances ready for execution.
    """
    parser = WorkflowParser(workflow_json)
    parser.parse()
    return parser.nodes


class WorkflowParser:
    def __init__(self, workflow_json: str):
        self.workflow_json = workflow_json
        self.graph: Dict[str, Any] = {}
        self.nodes: List[Node] = []

    def parse(self) -> None:
        self.graph = json.loads(self.workflow_json)
        self._build_nodes()

    def _build_nodes(self) -> None:
        for node_id, node_config in self.graph['nodes'].items():
            node_class = self._get_node_class(node_config['type'])
            self.nodes.append(node_class(node_config))

    def _get_node_class(self, node_type: str) -> type[Node]:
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

if __name__ == '__main__':
    import sys
    from .serializer import serialize_workflow

    if len(sys.argv) != 2:
        print('Usage: python -m core.workflows.parser --workflow <path>')
        sys.exit(1)

    workflow_path = sys.argv[1]
    with open(workflow_path, 'r') as f:
        parser = WorkflowParser(f.read())
        parser.parse()
        print(json.dumps(serialize_workflow(parser.nodes), indent=2))