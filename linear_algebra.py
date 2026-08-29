"""Linear algebra helpers for Mathematics Assistant."""

from __future__ import annotations

import re

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)


def _locals() -> dict:
    return {
        "Matrix": sp.Matrix,
        "eye": sp.eye,
        "zeros": sp.zeros,
        "ones": sp.ones,
        "sqrt": sp.sqrt,
        "pi": sp.pi,
        "I": sp.I,
    }


def pretty(expr) -> str:
    if isinstance(expr, sp.Matrix):
        return pretty_matrix(expr)
    if isinstance(expr, (list, tuple)):
        return ", ".join(pretty(item) for item in expr)
    return str(expr).replace("**", "^").replace("*", "·")


def pretty_matrix(matrix: sp.Matrix) -> str:
    rows = []
    for row in matrix.tolist():
        rows.append("[" + ", ".join(pretty(x) for x in row) + "]")
    return "[" + ", ".join(rows) + "]"


def parse_matrix(text: str) -> sp.Matrix:
    raw = text.strip()
    if re.match(r"^(?:Matrix|matrix)\s*\(", raw):
        expr = parse_expr(raw, local_dict=_locals(), transformations=TRANSFORMATIONS)
    elif raw.startswith("["):
        expr = parse_expr(
            f"Matrix({raw})",
            local_dict=_locals(),
            transformations=TRANSFORMATIONS,
        )
    else:
        raise ValueError(f"Not a matrix: {text}")
    return sp.Matrix(expr)


def parse_vector(text: str) -> sp.Matrix:
    raw = text.strip()
    if raw.startswith("(") and raw.endswith(")"):
        raw = "[" + raw[1:-1] + "]"
    if raw.startswith("[") and not raw.startswith("[["):
        expr = parse_expr(
            f"Matrix({raw})",
            local_dict=_locals(),
            transformations=TRANSFORMATIONS,
        )
        vec = sp.Matrix(expr)
        if vec.rows == 1:
            return vec.T
        return vec
    return parse_matrix(raw)


def _split_top_binop(text: str) -> tuple[str, str, str] | None:
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        elif depth == 0 and ch in "+-*":
            # avoid unary minus at start
            if ch == "-" and i == 0:
                i += 1
                continue
            left = text[:i].strip()
            right = text[i + 1 :].strip()
            if left and right:
                return left, ch, right
        i += 1
    return None


def detect_linear_algebra(raw: str) -> dict | None:
    text = raw.strip().replace("×", "*").replace("−", "-")
    lowered = text.lower()

    unary_ops = {
        "det": "det",
        "determinant": "det",
        "inv": "inv",
        "inverse": "inv",
        "transpose": "transpose",
        "rank": "rank",
        "rref": "rref",
        "trace": "trace",
        "nullspace": "nullspace",
        "eigenvals": "eigenvals",
        "eigenvalues": "eigenvals",
        "eigenvects": "eigenvects",
        "eigenvectors": "eigenvects",
        "eigen": "eigen",
    }

    for name, kind in unary_ops.items():
        m = re.match(rf"^{name}\s*\((.+)\)$", text, flags=re.I | re.S)
        if m:
            return {"kind": kind, "matrix": parse_matrix(m.group(1))}

    # solve(A, b) for Ax = b
    m = re.match(r"^(?:solve|linsolve_matrix|solve_system)\s*\((.+)\)$", text, flags=re.I | re.S)
    if m:
        parts = _split_args(m.group(1))
        if len(parts) >= 2:
            return {
                "kind": "solve",
                "matrix": parse_matrix(parts[0]),
                "vector": parse_vector(parts[1]),
            }

    # dot(u, v) / cross(u, v)
    m = re.match(r"^dot\s*\((.+)\)$", text, flags=re.I | re.S)
    if m:
        parts = _split_args(m.group(1))
        if len(parts) >= 2:
            return {
                "kind": "dot",
                "u": parse_vector(parts[0]),
                "v": parse_vector(parts[1]),
            }
    m = re.match(r"^cross\s*\((.+)\)$", text, flags=re.I | re.S)
    if m:
        parts = _split_args(m.group(1))
        if len(parts) >= 2:
            return {
                "kind": "cross",
                "u": parse_vector(parts[0]),
                "v": parse_vector(parts[1]),
            }

    # Matrix binary ops: A * B, A + B, A - B
    if text.startswith("["):
        binop = _split_top_binop(text)
        if binop:
            left, op, right = binop
            if left.startswith("[") and right.startswith("["):
                kind = {"*": "mul", "+": "add", "-": "sub"}[op]
                return {
                    "kind": kind,
                    "left": parse_matrix(left),
                    "right": parse_matrix(right),
                }

    # Bare matrix display/identity check
    if (text.startswith("[[") or lowered.startswith("matrix(")) and "(" not in text.split("]")[0]:
        try:
            return {"kind": "matrix", "matrix": parse_matrix(text)}
        except Exception:
            pass

    return None


def _split_args(inner: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in inner:
        if ch in "[({":
            depth += 1
            current.append(ch)
        elif ch in "])}":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        parts.append("".join(current).strip())
    return parts


def explain_linear_algebra(question: str, task: dict, lang: str, t) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    kind = task["kind"]

    if kind == "matrix":
        M = task["matrix"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'la_show')}")
        steps.append(f"         {pretty_matrix(M)}")
        steps.append(f"         shape = {M.rows}×{M.cols}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty_matrix(M)}")
        return "\n".join(steps)

    if kind in {"det", "inv", "transpose", "rank", "rref", "trace", "nullspace", "eigenvals", "eigenvects", "eigen"}:
        M = task["matrix"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'la_identify')}")
        steps.append(f"         A = {pretty_matrix(M)}")

        if kind == "det":
            steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_det')}")
            result = M.det()
            steps.append(f"         det(A) = {pretty(result)}")
            steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
            return "\n".join(steps)

        if kind == "inv":
            steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_inv')}")
            if M.rows != M.cols:
                raise ValueError("Inverse needs a square matrix")
            if M.det() == 0:
                steps.append(f"         det(A) = 0")
                steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'la_singular')}")
                return "\n".join(steps)
            result = M.inv()
            steps.append(f"         A^(-1) = {pretty_matrix(result)}")
            steps.append(f"\n{t(lang, 'answer')}: {pretty_matrix(result)}")
            return "\n".join(steps)

        if kind == "transpose":
            steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_transpose')}")
            result = M.T
            steps.append(f"         A^T = {pretty_matrix(result)}")
            steps.append(f"\n{t(lang, 'answer')}: {pretty_matrix(result)}")
            return "\n".join(steps)

        if kind == "rank":
            steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_rank')}")
            result = M.rank()
            steps.append(f"         rank(A) = {result}")
            steps.append(f"\n{t(lang, 'answer')}: {result}")
            return "\n".join(steps)

        if kind == "rref":
            steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_rref')}")
            result, pivots = M.rref()
            steps.append(f"         RREF = {pretty_matrix(result)}")
            steps.append(f"         pivots = {list(pivots)}")
            steps.append(f"\n{t(lang, 'answer')}: {pretty_matrix(result)}")
            return "\n".join(steps)

        if kind == "trace":
            steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_trace')}")
            result = M.trace()
            steps.append(f"         tr(A) = {pretty(result)}")
            steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
            return "\n".join(steps)

        if kind == "nullspace":
            steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_null')}")
            basis = M.nullspace()
            if not basis:
                steps.append(f"         {t(lang, 'la_null_trivial')}")
                steps.append(f"\n{t(lang, 'answer')}: {{0}}")
                return "\n".join(steps)
            for i, vec in enumerate(basis, start=1):
                steps.append(f"         v{i} = {pretty_matrix(vec)}")
            steps.append(
                f"\n{t(lang, 'answer')}: "
                + ", ".join(pretty_matrix(v) for v in basis)
            )
            return "\n".join(steps)

        if kind in {"eigenvals", "eigen", "eigenvects"}:
            steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_eigen')}")
            vals = M.eigenvals()
            for val, mult in vals.items():
                steps.append(f"         λ = {pretty(val)} (mult={mult})")
            if kind in {"eigen", "eigenvects"}:
                steps.append(f"{t(lang, 'step')} 3: {t(lang, 'la_eigenvects')}")
                for val, mult, basis in M.eigenvects():
                    steps.append(f"         λ = {pretty(val)} (mult={mult})")
                    for j, vec in enumerate(basis, start=1):
                        steps.append(f"         eigenvector {j}: {pretty_matrix(vec)}")
                answer = "; ".join(
                    f"λ={pretty(val)} -> "
                    + ", ".join(pretty_matrix(v) for v in basis)
                    for val, mult, basis in M.eigenvects()
                )
                steps.append(f"\n{t(lang, 'answer')}: {answer}")
            else:
                answer = ", ".join(
                    f"{pretty(val)} (×{mult})" for val, mult in vals.items()
                )
                steps.append(f"\n{t(lang, 'answer')}: {answer}")
            return "\n".join(steps)

    if kind in {"mul", "add", "sub"}:
        A, B = task["left"], task["right"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'la_identify')}")
        steps.append(f"         A = {pretty_matrix(A)}")
        steps.append(f"         B = {pretty_matrix(B)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_binop')}")
        if kind == "mul":
            result = A * B
            steps.append(f"         A · B = {pretty_matrix(result)}")
        elif kind == "add":
            result = A + B
            steps.append(f"         A + B = {pretty_matrix(result)}")
        else:
            result = A - B
            steps.append(f"         A − B = {pretty_matrix(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty_matrix(result)}")
        return "\n".join(steps)

    if kind == "solve":
        A, b = task["matrix"], task["vector"]
        if b.cols != 1:
            b = b.T if b.rows == 1 else b
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'la_solve')}")
        steps.append(f"         A = {pretty_matrix(A)}")
        steps.append(f"         b = {pretty_matrix(b)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'la_solve_compute')}")
        try:
            result = A.solve(b)
            steps.append(f"         x = {pretty_matrix(result)}")
            steps.append(f"\n{t(lang, 'answer')}: {pretty_matrix(result)}")
        except Exception:
            # fallback to least squares / general solution via gauss jordan
            aug = A.row_join(b)
            rref, _ = aug.rref()
            steps.append(f"         RREF[A|b] = {pretty_matrix(rref)}")
            steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'la_no_unique')}")
        return "\n".join(steps)

    if kind == "dot":
        u, v = task["u"], task["v"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'la_dot')}")
        steps.append(f"         u = {pretty_matrix(u)}")
        steps.append(f"         v = {pretty_matrix(v)}")
        result = (u.T * v)[0]
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        steps.append(f"         u · v = {pretty(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "cross":
        u, v = task["u"], task["v"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'la_cross')}")
        steps.append(f"         u = {pretty_matrix(u)}")
        steps.append(f"         v = {pretty_matrix(v)}")
        result = u.cross(v)
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        steps.append(f"         u × v = {pretty_matrix(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty_matrix(result)}")
        return "\n".join(steps)

    raise ValueError(f"Unknown linear algebra kind: {kind}")
