"""src/generation/sandbox.py — Hộp cát thực thi Python/SymPy an toàn (AST Whitelist + timeout=2.0s)."""
from __future__ import annotations

import ast
import subprocess
import sys
from typing import Any

ALLOWED_MODULES = {"math", "sympy"}
FORBIDDEN_NAMES = {
    "os", "sys", "subprocess", "socket", "urllib", "requests", "http",
    "pathlib", "shutil", "ctypes", "pickle", "marshal", "importlib",
    "open", "eval", "exec", "__import__", "compile", "globals", "locals",
    "getattr", "setattr", "delattr", "input", "breakpoint", "vars", "dir", "type",
    "__builtins__", "__loader__", "__spec__",
    "sympify", "parse_expr", "lambdify", "parsing", "utilities", "external",
}
BLOCKED_SUBMODULES = {
    "sympy.parsing", "sympy.utilities", "sympy.external", "sympy.codegen", "sympy.interactive",
}
BLOCKED_SYMPY_ATTRS = {
    "sympify", "parse_expr", "lambdify", "parsing", "utilities", "external", "codegen", "interactive",
}


def validate_ast(code: str) -> None:
    """Kiểm tra AST chặt chẽ: chỉ cho phép math/sympy, cấm toàn bộ API hệ thống và dunder escape."""
    if not code or not code.strip():
        raise ValueError("Mã Python rỗng.")
    if len(code) > 4000:
        raise ValueError("Mã Python vượt quá giới hạn an toàn 4000 ký tự.")

    tree = ast.parse(code)
    for node in ast.walk(tree):
        # _blocked_submod_guard
        if isinstance(node, ast.Import):
            for _al in node.names:
                if any(_al.name == _b or _al.name.startswith(_b + '.') for _b in BLOCKED_SUBMODULES):
                    raise ValueError(f'Cấm import module: {_al.name}')
        if isinstance(node, ast.ImportFrom):
            _fm = node.module or ''
            if any(_fm == _b or _fm.startswith(_b + '.') for _b in BLOCKED_SUBMODULES):
                raise ValueError(f'Cấm import từ module: {node.module}')
            for _al in node.names:
                if _al.name in BLOCKED_SYMPY_ATTRS or _al.name in FORBIDDEN_NAMES:
                    raise ValueError(f'Cấm import tên nguy hiểm: {_al.name}')
        if isinstance(node, ast.Attribute) and node.attr in BLOCKED_SYMPY_ATTRS:
            raise ValueError(f'Cấm truy cập thuộc tính nguy hiểm: {node.attr}')
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    raise ValueError(f"Cấm import module: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_MODULES:
                raise ValueError(f"Cấm import từ module: {node.module}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise ValueError(f"Cấm sử dụng định danh nguy hiểm: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_NAMES or node.attr.startswith("__"):
                raise ValueError(f"Cấm truy cập thuộc tính nguy hiểm: {node.attr}")


def safe_exec_python(code: str, timeout_sec: float = 2.0) -> dict[str, Any]:
    """Thực thi code Python/SymPy trong tiến trình con cô lập (-I) với timeout cứng 2.0 giây."""
    try:
        validate_ast(code)
    except Exception as exc:
        return {"ok": False, "output": "", "error": f"AST Blocked: {exc}"}

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            return {"ok": False, "output": "", "error": proc.stderr.strip()}
        return {"ok": True, "output": proc.stdout.strip(), "error": ""}
    except subprocess.TimeoutExpired:
        return {"ok": False, "output": "", "error": f"Execution timeout (> {timeout_sec}s)"}