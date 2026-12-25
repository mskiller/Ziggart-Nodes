"""Shared pytest helpers and fixtures for Ziggart-Nodes tests."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_ziggart_package(alias: str = "_ziggart_shared_test_pkg") -> Any:
    """Load the full Ziggart-Nodes root package cleanly once per alias."""
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(
        alias,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not build module spec for Ziggart-Nodes __init__.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _isolate_operator_config(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory):
    """Prevent local operator ziggart_config.json on disk from leaking into unit tests (matches CI)."""
    nonexistent = tmp_path_factory.mktemp("ziggart_op_cfg") / "absent_ziggart_config.json"
    monkeypatch.setenv("ZIGGART_OPERATOR_CONFIG_PATH", str(nonexistent))


@pytest.fixture(scope="session")
def ziggart_pkg():
    return load_ziggart_package()
