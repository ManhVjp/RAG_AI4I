"""src/generation/sandbox.py — Hộp cát thực thi Python/SymPy an toàn (AST Whitelist + timeout=2.0s)."""
from __future__ import annotations

import ast
import subprocess
import sys
from typing import Any

ALLOWED_MODULES = {"math", "sympy"}
STRIPPABLE_SAFE_MODULES = {"math", "cmath", "fractions", "decimal", "statistics", "numpy"}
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

_SAFE_PRELUDE_TEMPLATE = """import math as _m
import cmath as _cm
import statistics as _st
from fractions import Fraction
from decimal import Decimal

class _NumpyShim:
    pi = _m.pi
    e = _m.e
    inf = _m.inf
    nan = _m.nan
    @staticmethod
    def _apply1(fn, x):
        if isinstance(x, (list, tuple)):
            return [fn(v) for v in x]
        return fn(x)
    def log2(self, x): return self._apply1(_m.log2, x)
    def log10(self, x): return self._apply1(_m.log10, x)
    def log(self, x): return self._apply1(_m.log, x)
    def sqrt(self, x): return self._apply1(_m.sqrt, x)
    def exp(self, x): return self._apply1(_m.exp, x)
    def floor(self, x): return self._apply1(_m.floor, x)
    def ceil(self, x): return self._apply1(_m.ceil, x)
    def fabs(self, x): return self._apply1(_m.fabs, x)
    def sin(self, x): return self._apply1(_m.sin, x)
    def cos(self, x): return self._apply1(_m.cos, x)
    def tan(self, x): return self._apply1(_m.tan, x)
    def abs(self, x): return self._apply1(abs, x)
    def round(self, x, n=0): return [round(v, n) for v in x] if isinstance(x, (list, tuple)) else round(x, n)
    def power(self, a, b): return a ** b
    def array(self, x, *args, **kwargs): return list(x) if isinstance(x, (list, tuple)) else [x]
    def asarray(self, x, *args, **kwargs): return self.array(x)
    def mean(self, x):
        vals = list(x) if isinstance(x, (list, tuple)) else [x]
        return sum(vals) / len(vals)
    def sum(self, x): return sum(x) if isinstance(x, (list, tuple)) else x
    def min(self, x): return min(x) if isinstance(x, (list, tuple)) else x
    def max(self, x): return max(x) if isinstance(x, (list, tuple)) else x
    def prod(self, x):
        p = 1
        for v in (x if isinstance(x, (list, tuple)) else [x]):
            p *= v
        return p
    def clip(self, x, lo, hi):
        return self._apply1(lambda v: lo if v < lo else (hi if v > hi else v), x)
    def isclose(self, a, b, rtol=1e-5, atol=1e-8):
        return _m.isclose(a, b, rel_tol=rtol, abs_tol=atol)

math = _m
cmath = _cm
statistics = _st
np = _NumpyShim()
numpy = np
sqrt = _m.sqrt
log = _m.log
log2 = _m.log2
log10 = _m.log10
exp = _m.exp
floor = _m.floor
ceil = _m.ceil
fabs = _m.fabs
pi = _m.pi
e = _m.e
sin = _m.sin
cos = _m.cos
tan = _m.tan
"""


def _strip_safe_imports(code: str) -> tuple[str, list[str]]:
    """Loại bỏ các lệnh import an toàn (numpy, math, fractions...) và tạo ánh xạ alias tương ứng sang shim."""
    tree = ast.parse(code)
    new_body: list[ast.stmt] = []
    alias_lines: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            kept_names = []
            for al in node.names:
                root_mod = al.name.split(".")[0]
                if root_mod in STRIPPABLE_SAFE_MODULES and al.name == root_mod:
                    as_name = al.asname or root_mod
                    if as_name in FORBIDDEN_NAMES or as_name.startswith("__"):
                        raise ValueError(f"Cấm đặt alias nguy hiểm: {as_name}")
                    if as_name != root_mod:
                        alias_lines.append(f"{as_name} = {root_mod}")
                else:
                    kept_names.append(al)
            if kept_names:
                node.names = kept_names
                new_body.append(node)
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            root_mod = mod_name.split(".")[0]
            if root_mod in STRIPPABLE_SAFE_MODULES:
                for al in node.names:
                    if al.name in FORBIDDEN_NAMES or al.name.startswith("__"):
                        raise ValueError(f"Cấm import tên nguy hiểm: {al.name}")
                    if al.name == "*":
                        continue
                    as_name = al.asname or al.name
                    if as_name in FORBIDDEN_NAMES or as_name.startswith("__"):
                        raise ValueError(f"Cấm đặt alias nguy hiểm: {as_name}")
                    src_expr = f"{root_mod}.{al.name}" if root_mod in ("math", "cmath", "numpy", "statistics") else al.name
                    alias_lines.append(f"{as_name} = {src_expr}")
            else:
                new_body.append(node)
        else:
            new_body.append(node)
    tree.body = new_body
    ast.fix_missing_locations(tree)
    return ast.unparse(tree), alias_lines


def _validate_ast_tree(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for _al in node.names:
                if any(_al.name == _b or _al.name.startswith(_b + ".") for _b in BLOCKED_SUBMODULES):
                    raise ValueError(f"Cấm import module: {_al.name}")
                if _al.name.split(".")[0] not in ALLOWED_MODULES:
                    raise ValueError(f"Cấm import module: {_al.name}")
        elif isinstance(node, ast.ImportFrom):
            _fm = node.module or ""
            if any(_fm == _b or _fm.startswith(_b + ".") for _b in BLOCKED_SUBMODULES):
                raise ValueError(f"Cấm import từ module: {node.module}")
            if _fm.split(".")[0] not in ALLOWED_MODULES:
                raise ValueError(f"Cấm import từ module: {node.module}")
            for _al in node.names:
                if _al.name in BLOCKED_SYMPY_ATTRS or _al.name in FORBIDDEN_NAMES:
                    raise ValueError(f"Cấm import tên nguy hiểm: {_al.name}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise ValueError(f"Cấm sử dụng định danh nguy hiểm: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_SYMPY_ATTRS or node.attr in FORBIDDEN_NAMES or node.attr.startswith("__"):
                raise ValueError(f"Cấm truy cập thuộc tính nguy hiểm: {node.attr}")


def validate_ast(code: str) -> None:
    """Kiểm tra AST chặt chẽ: cho phép math/sympy/numpy shim an toàn, cấm toàn bộ API hệ thống và dunder escape."""
    if not code or not code.strip():
        raise ValueError("Mã Python rỗng.")
    if len(code) > 4000:
        raise ValueError("Mã Python vượt quá giới hạn an toàn 4000 ký tự.")
    stripped, _ = _strip_safe_imports(code)
    _validate_ast_tree(ast.parse(stripped))


def _append_auto_print_if_needed(code: str) -> str:
    """Nếu dòng lệnh cuối là biểu thức độc lập (kiểu REPL, vd `T_B_micros`) mà chưa gọi print(), tự bọc print để tránh stdout rỗng."""
    tree = ast.parse(code)
    if not tree.body:
        return code
    last_stmt = tree.body[-1]
    if not isinstance(last_stmt, ast.Expr):
        return code
    # Bỏ qua nếu lệnh cuối đã là print(...)
    if isinstance(last_stmt.value, ast.Call):
        fn = last_stmt.value.func
        if isinstance(fn, ast.Name) and fn.id == "print":
            return code
    # Bọc biểu thức cuối bằng _ai4i_res = (<expr>); print(_ai4i_res) nếu không phải None
    try:
        expr_src = ast.unparse(last_stmt.value)
        lines = code.splitlines()
        start_ln = max(0, (last_stmt.lineno or len(lines)) - 1)
        prefix = "\n".join(lines[:start_ln])
        tail = f"_ai4i_res = ({expr_src})\nif _ai4i_res is not None:\n    print(_ai4i_res)\n"
        return (prefix + "\n" + tail) if prefix.strip() else tail
    except Exception:
        return code


def safe_exec_python(code: str, timeout_sec: float = 4.5) -> dict[str, Any]:
    """Thực thi code Python/SymPy trong tiến trình con cô lập (-I) kèm shim math/numpy thuần Python an toàn."""
    try:
        validate_ast(code)
        stripped_code, alias_lines = _strip_safe_imports(code)
        exec_user = _append_auto_print_if_needed(stripped_code)
        # Nếu code gán `ans = ...` nhưng không gọi print(), tự in `ans`
        if "print(" not in exec_user and "ans" in exec_user:
            exec_user = exec_user + "\ntry:\n    print(ans)\nexcept NameError:\n    pass\n"
        _validate_ast_tree(ast.parse(exec_user))
        alias_block = "\n".join(alias_lines) + ("\n" if alias_lines else "")
        full_exec = _SAFE_PRELUDE_TEMPLATE + "\n" + alias_block + exec_user
    except Exception as exc:
        detail = str(exc).strip() or "không có chi tiết"
        return {"ok": False, "output": "", "error": f"AST Blocked: {type(exc).__name__}: {detail}"}

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_exec],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            err_txt = (proc.stderr or "").strip() or (proc.stdout or "").strip() or (
                f"Tiến trình Sandbox thoát mã {proc.returncode} không có thông báo stderr."
            )
            return {"ok": False, "output": "", "error": err_txt}
        return {"ok": True, "output": proc.stdout.strip(), "error": ""}
    except subprocess.TimeoutExpired:
        return {"ok": False, "output": "", "error": f"Execution timeout (> {timeout_sec}s)"}
    except Exception as exc:
        detail = str(exc).strip() or "không có chi tiết"
        return {"ok": False, "output": "", "error": f"Sandbox Error: {type(exc).__name__}: {detail}"}