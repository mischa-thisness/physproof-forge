"""The top-level names a module imports, for the tests that keep modules free of third-party packages."""
from __future__ import annotations

import ast
import sys
from pathlib import Path


def third_party_imports(path: Path, own: tuple[str, ...] = ()) -> set[str]:
    """Imported top-level names that are neither in the standard library nor in `own`."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names - set(sys.stdlib_module_names) - set(own)
