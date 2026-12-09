"""What a result was computed with: the code (without comments and docstrings) and the machine.

* :func:`code_text`: a Python source reduced to its code, so that a change of a comment or a
  docstring does not count as a change of the code;
* :func:`imports` and :func:`closure`: the ``dfgx`` modules a module imports, directly and through
  the modules it imports (found in the source, without running it);
* :func:`files_hash`: SHA-256 over the code of a set of modules; :func:`package_hash`: of a
  sub-package or module of ``dfgx`` (the key of the timed runs and of the cached fronts);
* :func:`machine`: system, architecture and processor count.
"""
from __future__ import annotations

import ast
import hashlib
import os
import platform
from collections.abc import Iterable
from functools import cache
from pathlib import Path

BASE = Path(__file__).resolve().parent          # the folder of the package dfgx


def code_text(path: str | os.PathLike) -> bytes:
    """The code of a Python source without its comments and docstrings: the dump of its syntax
    tree (the dump depends on the Python version, which the project pins)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree, annotate_fields=False).encode()


def _module_file(target: Path) -> Path | None:
    """The source of the module or package at ``target`` (a path without suffix), if it is in dfgx."""
    if target.with_suffix(".py").is_file():
        return target.with_suffix(".py")
    if (target / "__init__.py").is_file():
        return target / "__init__.py"
    return None


@cache
def imports(path: Path) -> frozenset[Path]:
    """The ``dfgx`` sources that the module at ``path`` imports (anywhere in it, also inside
    functions). ``from package import name`` gives the package and, when ``name`` is one of its
    modules, that module; ``from . import name`` the module ``name`` alone. The packages above an
    imported module are not followed."""
    path = Path(path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[Path] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "dfgx" or a.name.startswith("dfgx."):
                    f = _module_file(BASE.joinpath(*a.name.split(".")[1:]))
                    if f:
                        found.add(f)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                root = path.parent
                for _ in range(node.level - 1):
                    root = root.parent
                parts = node.module.split(".") if node.module else []
            elif node.module and (node.module == "dfgx" or node.module.startswith("dfgx.")):
                root, parts = BASE, node.module.split(".")[1:]
            else:
                continue
            target = root.joinpath(*parts)
            base_file = _module_file(target)
            if base_file is None:
                continue
            if base_file.name != "__init__.py" or base_file.parent != target:
                found.add(base_file)                     # a plain module: the names come from it
                continue
            if node.module:                              # "from package import ...": the package itself
                found.add(base_file)
            for a in node.names:                         # and the sub-modules among the names
                found.add(_module_file(target / a.name) or base_file)
    found.discard(path)
    return frozenset(found)


def closure(start: Iterable[Path]) -> list[Path]:
    """``start`` and every ``dfgx`` source reachable from it through :func:`imports`, sorted."""
    seen: set[Path] = set()
    todo = [Path(p).resolve() for p in start]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        todo.extend(imports(p))
    return sorted(seen)


def files_hash(paths: Iterable[Path]) -> str:
    """SHA-256 over the paths (relative to the package) and the code of ``paths``."""
    h = hashlib.sha256()
    for p in sorted(Path(x).resolve() for x in paths):
        h.update(p.relative_to(BASE).as_posix().encode() + b"\0" + code_text(p) + b"\0")
    return h.hexdigest()


def package_files(*names: str) -> list[Path]:
    """The sources of the sub-packages or modules ``names`` of dfgx (``"exact"``, ``"model.py"``)."""
    out: list[Path] = []
    for name in names:
        p = BASE / name
        if p.is_dir():
            out += sorted(p.rglob("*.py"))
        elif p.is_file():
            out.append(p)
        else:
            raise ValueError(f"no module or package {name!r} in dfgx")
    return out


@cache
def package_hash(*names: str) -> str:
    """:func:`files_hash` of :func:`package_files`; e.g. ``package_hash("exact")``."""
    return files_hash(package_files(*names))


def machine() -> dict:
    return {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count()}


def hardware() -> dict:
    """:func:`machine` without the release of the operating system (which changes with updates)."""
    return {k: v for k, v in machine().items() if k != "release"}
