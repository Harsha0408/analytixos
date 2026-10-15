"""Tenant identity and physical-object namespacing helpers.

Callers must supply tenant identity from authentication or trusted deployment
configuration. These helpers do not implement authentication themselves.
"""
from __future__ import annotations
import os
import re


def resolve_tenant_id(tenant_id: str | None = None) -> str:
    candidate = str(tenant_id or os.getenv("ANALYTIXOS_TENANT_ID") or "").strip()
    environment = str(os.getenv("ANALYTIXOS_ENV", "development")).strip().casefold()
    if not candidate:
        if environment in {"prod", "production", "staging"}:
            raise RuntimeError("A trusted tenant identity is required in production/staging.")
        candidate = "pilot_tenant"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", candidate):
        raise ValueError("Tenant ID must be a 1–64 character opaque identifier without path separators.")
    return candidate


def namespace_physical_name(name: str, namespace: str | None = None, *, max_length: int = 250) -> str:
    """Prefix an uploaded object name with a safe tenant/project namespace."""
    base = re.sub(r"[^A-Za-z0-9_]", "_", str(name or "source")).strip("_").upper() or "SOURCE"
    if namespace:
        safe_namespace = re.sub(r"[^A-Za-z0-9_]", "_", str(namespace)).strip("_").upper()[:48]
        base = f"{safe_namespace}_{base}"
    return base[:max(1, min(250, int(max_length)))]
