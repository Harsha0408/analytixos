"""Regression guard for the v38 bootstrap NameError caused by method binding."""
from __future__ import annotations

import ast
from pathlib import Path


def test_execute_agent_is_instance_bound_and_uses_instance_artifact_store():
    source_path = Path("app/workflows/langgraph_workflow.py")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    workflow_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LangGraphPlatformWorkflow"
    )
    method = next(
        node for node in workflow_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_execute_agent"
    )

    assert method.args.args[0].arg == "self"
    assert not any(
        isinstance(decorator, ast.Name) and decorator.id == "classmethod"
        or isinstance(decorator, ast.Attribute) and decorator.attr == "classmethod"
        for decorator in method.decorator_list
    )

    loaded_names = {
        node.id for node in ast.walk(method)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    assert "self" in loaded_names
    assert "cls" not in loaded_names

    attributes = {
        node.attr for node in ast.walk(method)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self"
    }
    assert "state_artifact_store" in attributes
    assert "_node_for_stage" in attributes
