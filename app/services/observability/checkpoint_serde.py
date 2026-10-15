"""Restricted, application-owned LangGraph checkpoint serialization.

Only data-model classes defined by this application are added to the msgpack
allowlist. Third-party or arbitrary dynamically imported classes are not
allowed to be reconstructed from SQLite checkpoint payloads.
"""
from __future__ import annotations

import dataclasses
import importlib
import inspect
import pkgutil
from enum import Enum
from functools import lru_cache
from typing import Any

from pydantic import BaseModel


@lru_cache(maxsize=1)
def checkpoint_data_types() -> tuple[type, ...]:
    """Return concrete application-owned Pydantic/Enum/dataclass types.

    LangGraph checkpoints may contain nested artifact models and enum values
    because the graph's state contract is ``PlatformFactoryState``. Register
    only DTO-like classes from ``app.artifacts`` and the state module, rather
    than allowing every type from every module.
    """
    module_names: set[str] = {"app.state.platform_state"}
    try:
        package = importlib.import_module("app.artifacts")
        package_path = getattr(package, "__path__", None)
        if package_path:
            for module_info in pkgutil.walk_packages(package_path, package.__name__ + "."):
                module_names.add(module_info.name)
    except Exception:
        # The explicitly listed state module below is still useful in a minimal
        # installation; import failures are reported by normal app startup/tests.
        pass

    allowed: dict[tuple[str, str], type] = {}
    for module_name in sorted(module_names):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        for value in vars(module).values():
            if not inspect.isclass(value):
                continue
            if not value.__module__.startswith(("app.artifacts.", "app.state.platform_state")):
                continue
            try:
                is_pydantic_model = issubclass(value, BaseModel)
                is_enum = issubclass(value, Enum)
            except TypeError:
                continue
            if is_pydantic_model or is_enum or dataclasses.is_dataclass(value):
                allowed[(value.__module__, value.__name__)] = value

    return tuple(allowed[key] for key in sorted(allowed))


def build_checkpoint_serde():
    """Build a strict LangGraph JSON/msgpack serializer with an app DTO allowlist."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    allowed_types = checkpoint_data_types()
    if not allowed_types:
        raise RuntimeError("No application data types were registered for checkpoint serialization")

    # Pass exact (module, symbol) pairs rather than module-prefix rules. This is
    # compatible with LangGraph's allowlist contract across supported versions and
    # also permits reading legacy JSON-format checkpoints written before msgpack.
    exact_symbols = tuple((value.__module__, value.__name__) for value in allowed_types)
    serializer = JsonPlusSerializer(
        allowed_msgpack_modules=exact_symbols,
        allowed_json_modules=exact_symbols,
    )
    # Fail fast if an installed LangGraph version silently ignores the policy.
    # Never fall back to allow-all deserialization: that would suppress warnings
    # by weakening checkpoint security rather than fixing the configuration.
    configured = getattr(serializer, "_allowed_msgpack_modules", None)
    if configured is True or configured is None:
        raise RuntimeError("LangGraph checkpoint serializer did not retain the explicit msgpack allowlist")
    missing = set(exact_symbols) - set(configured)
    if missing:
        raise RuntimeError(f"LangGraph checkpoint serializer dropped allowlisted application types: {sorted(missing)[:5]}")
    return serializer
