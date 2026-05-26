"""
Tests for the workflow engine system.
"""

import json
import unittest
from unittest.mock import patch, MagicMock

# Import the workflow engine components
from core.workflows.engine import WorkflowEngine
from core.workflows.parser import WorkflowParser, parse_workflow
from core.workflows.serializer import serialize_workflow, deserialize_workflow
from core.pipelines.base import GenerationResult


class TestWorkflowEngine(unittest.TestCase):
    """Tests for the WorkflowEngine with mocked dependencies."""

    def test_workflow_parsing(self):
        """Test that a workflow JSON can be parsed correctly."""
        with open('workflows/image/simple_txt2img.json', 'r') as f:
            workflow_json = f.read()
        parser = WorkflowParser(workflow_json)
        parser.parse()

        self.assertIn('nodes', parser.graph)
        self.assertIn('txt2img', parser.graph['nodes'])
        self.assertEqual(len(parser.nodes), 1)
        # params is the full node config dict
        self.assertIn('params', parser.nodes[0].params)
        self.assertEqual(parser.nodes[0].params['params']['prompt'], 'a cat')

    def test_workflow_engine_loading(self):
        """Test that WorkflowEngine loads a workflow JSON correctly."""
        engine = WorkflowEngine('workflows/image/simple_txt2img.json')
        self.assertIsNotNone(engine.graph)
        self.assertIn('nodes', engine.graph)
        self.assertEqual(len(engine.nodes), 1)
        self.assertEqual(engine.nodes[0].params['params']['prompt'], 'a cat')

    def test_serialization_roundtrip(self):
        """Test serialization and deserialization of GenerationResult."""
        result = GenerationResult(
            images=['output.png'],
            metadata={'prompt': 'a cat', 'pipeline': 'txt2img'},
            elapsed_seconds=0.123
        )
        serialized = serialize_workflow(result)
        self.assertIsInstance(serialized, dict)
        self.assertIn('images', serialized)
        self.assertIn('metadata', serialized)
        self.assertIn('elapsed_seconds', serialized)
        # serializer creates placeholder filenames
        self.assertEqual(len(serialized['images']), 1)
        self.assertEqual(serialized['metadata']['prompt'], 'a cat')

        restored = deserialize_workflow(serialized)
        self.assertEqual(restored.metadata['prompt'], 'a cat')
        self.assertAlmostEqual(restored.elapsed_seconds, 0.123)

    def test_parse_workflow_function(self):
        """Test the convenience parse_workflow function."""
        with open('workflows/image/simple_txt2img.json', 'r') as f:
            workflow_json = f.read()
        nodes = parse_workflow(workflow_json)
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0].params['params']['prompt'], 'a cat')

    def test_workflow_execution_with_mocked_node(self):
        """Test that execute() processes each node and aggregates results."""
        engine = WorkflowEngine('workflows/image/simple_txt2img.json')

        # Create a mock node that returns a known result
        mock_node = MagicMock()
        mock_node.params = {'prompt': 'a cat', 'width': 512, 'height': 512}
        mock_node.execute.return_value = GenerationResult(
            images=['img1.png'],
            metadata={'prompt': 'a cat'},
            elapsed_seconds=0.1
        )
        engine.nodes = [mock_node]

        result = engine.execute()
        self.assertEqual(len(result.images), 1)
        self.assertEqual(result.images[0], 'img1.png')
        self.assertEqual(result.metadata['prompt'], 'a cat')
        mock_node.execute.assert_called_once()


if __name__ == '__main__':
    unittest.main()