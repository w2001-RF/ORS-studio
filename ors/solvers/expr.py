"""Safe math-expression compiler for nonlinear objectives/constraints written
by the user or the LLM, e.g. "x**2 + 3*sin(y) - log(z+1)".
Only arithmetic, numbers, declared variables and whitelisted functions pass."""
from __future__ import annotations

import ast
import math
from typing import Callable, Sequence

_FUNCS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log,
    "log10": math.log10, "sqrt": math.sqrt, "abs": abs, "min": min, "max": max,
    "pow": pow, "floor": math.floor, "ceil": math.ceil, "atan": math.atan, "tanh": math.tanh,
}
_CONSTS = {"pi": math.pi, "e": math.e}
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load, ast.Call,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd,
            ast.IfExp, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def _parse_checked(expr: str, variables: Sequence[str]) -> ast.Expression:
    expr = expr.replace("^", "**")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"invalid expression {expr!r}: {e.msg}") from e
    names = set(variables)
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"forbidden syntax {type(node).__name__} in {expr!r}")
        if isinstance(node, ast.Name) and node.id not in names | _FUNCS.keys() | _CONSTS.keys():
            raise ValueError(f"unknown name {node.id!r} in {expr!r}; declared variables: {sorted(names)}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _FUNCS):
            raise ValueError(f"function not allowed in {expr!r}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError(f"only numeric constants allowed in {expr!r}")
    return tree


def compile_expr(expr: str, variables: Sequence[str]) -> Callable[[Sequence[float]], float]:
    tree = _parse_checked(expr, variables)
    code = compile(tree, "<expr>", "eval")
    var_list = list(variables)

    def fn(x: Sequence[float]) -> float:
        env = dict(_FUNCS, **_CONSTS)
        env.update(zip(var_list, (float(v) for v in x)))
        return float(eval(code, {"__builtins__": {}}, env))  # noqa: S307 - AST-whitelisted

    return fn


# ---- batch (vectorised) evaluation: NumPy on the CPU or CuPy on the GPU ------
class _Vectorise(ast.NodeTransformer):
    """`a if c else b` -> `_where(c, a, b)` so conditionals work element-wise."""

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        return ast.copy_location(ast.Call(ast.Name("_where", ast.Load()),
                                          [node.test, node.body, node.orelse], []), node)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        if len(node.ops) > 1:
            raise ValueError("chained comparisons cannot be vectorised")
        return self.generic_visit(node)


def _batch_funcs(xp) -> dict:
    def reduce(op):
        def fn(*args):
            out = args[0]
            for a in args[1:]:
                out = op(out, a)
            return out
        return fn
    return {"sin": xp.sin, "cos": xp.cos, "tan": xp.tan, "exp": xp.exp, "log": xp.log, "log10": xp.log10,
            "sqrt": xp.sqrt, "abs": xp.abs, "min": reduce(xp.minimum), "max": reduce(xp.maximum),
            "pow": xp.power, "floor": xp.floor, "ceil": xp.ceil, "atan": xp.arctan, "tanh": xp.tanh,
            "_where": xp.where}


def compile_batch(expr: str, variables: Sequence[str], xp=None) -> Callable:
    """Compile `expr` for a whole batch: fn(X) with X of shape (n, len(variables)) returns shape (n,).
    `xp` is the array module (numpy or cupy). Same whitelist as `compile_expr`; invalid domains
    (log of a negative, division by zero...) yield nan/inf instead of raising."""
    if xp is None:
        import numpy as xp
    tree = ast.fix_missing_locations(_Vectorise().visit(_parse_checked(expr, variables)))
    code = compile(tree, "<expr-batch>", "eval")
    funcs, var_list = _batch_funcs(xp), list(variables)

    def fn(X):
        env = dict(funcs, **_CONSTS)
        env.update((name, X[:, i]) for i, name in enumerate(var_list))
        with _quiet(xp):
            out = eval(code, {"__builtins__": {}}, env)  # noqa: S307 - AST-whitelisted
        return xp.broadcast_to(xp.asarray(out, dtype=xp.float64), (X.shape[0],))

    return fn


class _quiet:
    """Silence NumPy floating-point warnings (nan/inf are handled by the caller)."""

    def __init__(self, xp):
        self._ctx = xp.errstate(all="ignore") if hasattr(xp, "errstate") else None

    def __enter__(self):
        if self._ctx:
            self._ctx.__enter__()

    def __exit__(self, *exc):
        if self._ctx:
            self._ctx.__exit__(*exc)
