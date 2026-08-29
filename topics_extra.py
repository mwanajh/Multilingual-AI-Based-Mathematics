"""Extra math topics: sets, logic, coordinate geometry, functions, trig, LP, word problems."""

from __future__ import annotations

import itertools
import re
from typing import Callable

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)
SAFE = {
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
    "pi": sp.pi,
    "e": sp.E,
    "sec": sp.sec,
    "csc": sp.csc,
    "cot": sp.cot,
}


def _parse(text: str):
    return parse_expr(
        text.replace("^", "**"),
        local_dict=SAFE,
        transformations=TRANSFORMATIONS,
        evaluate=True,
    )


def _pretty(expr) -> str:
    return str(expr).replace("**", "^").replace("*", "·")


def _fmt_set(values) -> str:
    def key(v):
        try:
            return (0, float(v))
        except Exception:
            return (1, str(v))

    items = sorted(values, key=key)
    return "{" + ", ".join(_pretty(v) for v in items) + "}"


def _parse_set(text: str) -> set:
    inner = text.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1].strip()
    if not inner:
        return set()
    parts = [p.strip() for p in re.split(r",(?![^()]*\))", inner) if p.strip()]
    return {_parse(p) for p in parts}


TOPIC_MESSAGES = {
    "sw": {
        "topic_sets": "Operesheni ya seti.",
        "topic_logic": "Hesabu mantiki (logic).",
        "topic_coord": "Jiometri ya kuratibu (coordinate geometry).",
        "topic_func": "Kazi / function.",
        "topic_trig": "Trigonometria.",
        "topic_lp": "Linear programming (mipango mstari).",
        "topic_word": "Swali la maneno la kila siku.",
        "topic_compute": "Hesabu jibu.",
        "topic_truth": "Tengeneza jedwali la ukweli.",
        "topic_distance": "Umbali kati ya pointi mbili.",
        "topic_midpoint": "Kituo (midpoint).",
        "topic_slope": "Mteremko (slope).",
        "topic_line": "Equation ya mstari.",
        "topic_circle": "Equation ya duara.",
        "topic_eval_f": "Tathmini function.",
        "topic_simplify_f": "Rahisisha function.",
        "topic_trig_eval": "Hesabu thamani ya trigonometria.",
        "topic_trig_solve": "Tatua equation ya trigonometria.",
        "topic_lp_obj": "Andika function lengwa (objective).",
        "topic_lp_cons": "Orodhesha constraints.",
        "topic_lp_corner": "Angalia pembe (corner points).",
        "topic_lp_best": "Chagua thamani bora.",
        "topic_word_model": "Geuza swali kuwa equation / mfumo.",
        "topic_card": "Hesabu cardinality |A|.",
        "topic_subset": "Angalia subset.",
        "topic_power": "Power set P(A).",
        "topic_complement": "Complement A' katika universe U.",
    },
    "en": {
        "topic_sets": "Set operation.",
        "topic_logic": "Evaluate the logical expression.",
        "topic_coord": "Coordinate geometry.",
        "topic_func": "Function.",
        "topic_trig": "Trigonometry.",
        "topic_lp": "Linear programming.",
        "topic_word": "Everyday word problem.",
        "topic_compute": "Compute the result.",
        "topic_truth": "Build the truth table.",
        "topic_distance": "Distance between two points.",
        "topic_midpoint": "Midpoint of the segment.",
        "topic_slope": "Slope of the line.",
        "topic_line": "Equation of the line.",
        "topic_circle": "Equation of the circle.",
        "topic_eval_f": "Evaluate the function.",
        "topic_simplify_f": "Simplify the function.",
        "topic_trig_eval": "Evaluate the trigonometric value.",
        "topic_trig_solve": "Solve the trigonometric equation.",
        "topic_lp_obj": "Write the objective function.",
        "topic_lp_cons": "List the constraints.",
        "topic_lp_corner": "Check the corner points.",
        "topic_lp_best": "Pick the optimal value.",
        "topic_word_model": "Translate the story into an equation / system.",
        "topic_card": "Compute cardinality |A|.",
        "topic_subset": "Check subset relation.",
        "topic_power": "Power set P(A).",
        "topic_complement": "Complement A' in universe U.",
    },
    "ar": {
        "topic_sets": "عملية المجموعات.",
        "topic_logic": "احسب العبارة المنطقية.",
        "topic_coord": "الهندسة الإحداثية.",
        "topic_func": "الدالة.",
        "topic_trig": "حساب المثلثات.",
        "topic_lp": "البرمجة الخطية.",
        "topic_word": "مسألة كلامية يومية.",
        "topic_compute": "احسب الناتج.",
        "topic_truth": "ابنِ جدول الحقيقة.",
        "topic_distance": "المسافة بين نقطتين.",
        "topic_midpoint": "نقطة المنتصف.",
        "topic_slope": "ميل المستقيم.",
        "topic_line": "معادلة المستقيم.",
        "topic_circle": "معادلة الدائرة.",
        "topic_eval_f": "قيّم الدالة.",
        "topic_simplify_f": "بسّط الدالة.",
        "topic_trig_eval": "احسب القيمة المثلثية.",
        "topic_trig_solve": "حل المعادلة المثلثية.",
        "topic_lp_obj": "اكتب دالة الهدف.",
        "topic_lp_cons": "اكتب القيود.",
        "topic_lp_corner": "افحص نقاط الزوايا.",
        "topic_lp_best": "اختر القيمة المثلى.",
        "topic_word_model": "حوّل المسألة إلى معادلة / نظام.",
        "topic_card": "احسب عدد العناصر |A|.",
        "topic_subset": "تحقق من علاقة المجموعة الجزئية.",
        "topic_power": "مجموعة القوة P(A).",
        "topic_complement": "المتممة A' في الكون U.",
    },
}


def detect_extra(raw: str) -> dict | None:
    text = raw.strip()
    if not text:
        return None

    for detector in (
        detect_word_problem,
        detect_linear_programming,
        detect_logic,
        detect_sets_extra,
        detect_coordinate,
        detect_function,
        detect_trig,
    ):
        task = detector(text)
        if task:
            return task
    return None


def explain_extra(question: str, task: dict, lang: str, t: Callable) -> str:
    kind = task["kind"]
    if kind.startswith("set"):
        return explain_sets(question, task, lang, t)
    if kind.startswith("logic"):
        return explain_logic(question, task, lang, t)
    if kind.startswith("coord"):
        return explain_coord(question, task, lang, t)
    if kind.startswith("func"):
        return explain_function(question, task, lang, t)
    if kind.startswith("trig"):
        return explain_trig(question, task, lang, t)
    if kind.startswith("lp"):
        return explain_lp(question, task, lang, t)
    if kind.startswith("word"):
        return explain_word(question, task, lang, t)
    raise ValueError(f"Unknown extra topic: {kind}")


# ---------- Sets ----------
def detect_sets_extra(text: str) -> dict | None:
    prepared = text.strip()
    low = prepared.lower()

    m = re.match(
        r"^(?:\|A\||card(?:inality)?|n)\s*(?:\(|:|=)?\s*(\{.*?\})\s*\)?$",
        prepared,
        flags=re.I | re.S,
    )
    if m:
        return {"kind": "set_card", "A": _parse_set(m.group(1))}
    m = re.search(r"(?:cardinality|card|\|)\s*(\{.*?\})", prepared, flags=re.I | re.S)
    if m and ("card" in low or "|{" in prepared.replace(" ", "")):
        return {"kind": "set_card", "A": _parse_set(m.group(1))}

    m = re.match(
        r"^(\{.*?\})\s*(?:subset|⊆|subseteq|subset of)\s*(\{.*?\})$",
        prepared,
        flags=re.I | re.S,
    )
    if m:
        return {
            "kind": "set_subset",
            "A": _parse_set(m.group(1)),
            "B": _parse_set(m.group(2)),
        }

    m = re.match(
        r"^(?:power\s*set|powerset|P)\s*\(\s*(\{.*?\})\s*\)$",
        prepared,
        flags=re.I | re.S,
    )
    if m:
        return {"kind": "set_power", "A": _parse_set(m.group(1))}

    m = re.match(
        r"^(?:complement|A'|A′)\s*(?:\(|:)?\s*U\s*=\s*(\{.*?\})\s*,?\s*A\s*=\s*(\{.*?\})\s*\)?$",
        prepared,
        flags=re.I | re.S,
    )
    if m:
        return {
            "kind": "set_complement",
            "U": _parse_set(m.group(1)),
            "A": _parse_set(m.group(2)),
        }
    m = re.match(
        r"^U\s*=\s*(\{.*?\})\s*[;,]\s*A\s*=\s*(\{.*?\})\s*[;,]\s*(?:complement|A'|A′)",
        prepared,
        flags=re.I | re.S,
    )
    if m:
        return {
            "kind": "set_complement",
            "U": _parse_set(m.group(1)),
            "A": _parse_set(m.group(2)),
        }

    # Already handled in discrete, but catch "union of A and B" prose
    m = re.match(
        r"^(?:union|intersection|difference)\s+(?:of\s+)?(\{.*?\})\s+(?:and|with)\s+(\{.*?\})$",
        prepared,
        flags=re.I | re.S,
    )
    if m:
        op = "union" if prepared.lower().startswith("union") else (
            "intersect" if "inter" in prepared.lower() else "difference"
        )
        return {
            "kind": "set_op",
            "op": op,
            "left": _parse_set(m.group(1)),
            "right": _parse_set(m.group(2)),
        }
    return None


def explain_sets(question: str, task: dict, lang: str, t: Callable) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    kind = task["kind"]

    if kind == "set_card":
        A = task["A"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_card')}")
        steps.append(f"         A = {_fmt_set(A)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         |A| = {len(A)}")
        steps.append(f"\n{t(lang, 'answer')}: {len(A)}")
        return "\n".join(steps)

    if kind == "set_subset":
        A, B = task["A"], task["B"]
        ok = A.issubset(B)
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_subset')}")
        steps.append(f"         A = {_fmt_set(A)}")
        steps.append(f"         B = {_fmt_set(B)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         A ⊆ B ? {t(lang, 'true') if ok else t(lang, 'false')}")
        steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'true') if ok else t(lang, 'false')}")
        return "\n".join(steps)

    if kind == "set_power":
        A = task["A"]
        elems = list(A)
        power = []
        for r in range(len(elems) + 1):
            for combo in itertools.combinations(elems, r):
                power.append(set(combo))
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_power')}")
        steps.append(f"         A = {_fmt_set(A)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        shown = ", ".join(_fmt_set(s) for s in power)
        steps.append(f"         P(A) = {{{shown}}}")
        steps.append(f"\n{t(lang, 'answer')}: {{{shown}}}")
        return "\n".join(steps)

    if kind == "set_complement":
        U, A = task["U"], task["A"]
        result = U - A
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_complement')}")
        steps.append(f"         U = {_fmt_set(U)}")
        steps.append(f"         A = {_fmt_set(A)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         A' = U - A = {_fmt_set(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {_fmt_set(result)}")
        return "\n".join(steps)

    if kind == "set_op":
        left, right, op = task["left"], task["right"], task["op"]
        if op == "union":
            result = left | right
            symbol = "∪"
        elif op == "intersect":
            result = left & right
            symbol = "∩"
        else:
            result = left - right
            symbol = "−"
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_sets')}")
        steps.append(f"         {_fmt_set(left)} {symbol} {_fmt_set(right)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         {_fmt_set(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {_fmt_set(result)}")
        return "\n".join(steps)

    return f"{t(lang, 'parse_error', exc='sets')}"


# ---------- Logic ----------
def detect_logic(text: str) -> dict | None:
    low = text.lower().strip()
    if low.startswith("truth table") or low.startswith("truth:") or low.startswith("jedwali"):
        expr = re.sub(r"^(?:truth\s*table|truth|jedwali(?:\s+la\s+ukweli)?)\s*[:：-]?\s*", "", text, flags=re.I).strip()
        if expr:
            return {"kind": "logic_truth", "expr": expr}
    if re.search(r"\b(AND|OR|NOT|XOR|IMPLIES)\b", text) or any(
        s in text for s in ("∧", "∨", "¬", "→", "⊕")
    ):
        # Evaluate if only 0/1 literals, else truth table of free letters
        return {"kind": "logic_eval", "expr": text.strip()}
    m = re.match(r"^logic\s*[:：]\s*(.+)$", text, flags=re.I)
    if m:
        return {"kind": "logic_eval", "expr": m.group(1).strip()}
    return None


def _logic_to_sympy(expr: str):
    e = expr.strip()
    e = e.replace("∧", "&").replace("∨", "|").replace("¬", "~").replace("⊕", "^")
    e = re.sub(r"\bAND\b", "&", e, flags=re.I)
    e = re.sub(r"\bOR\b", "|", e, flags=re.I)
    e = re.sub(r"\bNOT\b", "~", e, flags=re.I)
    e = re.sub(r"\bXOR\b", "^", e, flags=re.I)
    e = re.sub(r"\bIMPLIES\b", ">>", e, flags=re.I)
    e = e.replace("→", ">>").replace("=>", ">>")
    # sympy: a >> b is Implies
    symbols = sorted(set(re.findall(r"\b([A-Za-z])\b", e)))
    local = {name: sp.Symbol(name) for name in symbols}
    # Replace >> with Implies via sympy parser carefully
    # Convert a >> b manually
    while ">>" in e:
        e = re.sub(
            r"(\([^()]+\)|[A-Za-z0-9_~&|^]+)\s*>>\s*(\([^()]+\)|[A-Za-z0-9_~&|^]+)",
            r"Implies(\1, \2)",
            e,
            count=1,
        )
    local.update({"Implies": sp.Implies, "true": sp.true, "false": sp.false, "True": True, "False": False})
    parsed = parse_expr(e, local_dict=local)
    return parsed, [sp.Symbol(s) for s in symbols]


def explain_logic(question: str, task: dict, lang: str, t: Callable) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    expr, symbols = _logic_to_sympy(task["expr"])
    steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_logic')}")
    steps.append(f"         {_pretty(expr)}")

    if not symbols:
        val = bool(sp.simplify(expr))
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         {t(lang, 'true') if val else t(lang, 'false')}")
        steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'true') if val else t(lang, 'false')}")
        return "\n".join(steps)

    steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_truth')}")
    header = " | ".join([str(s) for s in symbols] + ["result"])
    steps.append(f"         {header}")
    for values in itertools.product([False, True], repeat=len(symbols)):
        mapping = dict(zip(symbols, values))
        result = bool(expr.subs(mapping))
        bits = ["1" if v else "0" for v in values]
        bits.append("1" if result else "0")
        steps.append(f"         {' | '.join(bits)}")

    assigned = re.findall(r"([A-Za-z])\s*=\s*([01TrueFalse]+)", task["expr"], flags=re.I)
    if assigned:
        mapping = {}
        for name, val in assigned:
            mapping[sp.Symbol(name)] = val.lower() in {"1", "true", "t"}
        if all(s in mapping for s in symbols):
            result = bool(expr.subs(mapping))
            steps.append(f"{t(lang, 'step')} 3: {t(lang, 'topic_compute')}")
            steps.append(f"         {t(lang, 'true') if result else t(lang, 'false')}")
            steps.append(
                f"\n{t(lang, 'answer')}: {t(lang, 'true') if result else t(lang, 'false')}"
            )
            return "\n".join(steps)

    steps.append(f"\n{t(lang, 'answer')}: truth table ({len(symbols)} variables)")
    return "\n".join(steps)


# ---------- Coordinate geometry ----------
def _point(text: str) -> tuple:
    m = re.match(r"^\(?\s*([-+0-9./]+)\s*,\s*([-+0-9./]+)\s*\)?$", text.strip())
    if not m:
        raise ValueError(f"bad point: {text}")
    return _parse(m.group(1)), _parse(m.group(2))


def detect_coordinate(text: str) -> dict | None:
    low = text.lower().strip()

    m = re.match(
        r"^(?:distance|umbali)\s*(?:between|kati ya)?\s*\(?\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)?\s*(?:and|na|,)\s*\(?\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)?$",
        text,
        flags=re.I,
    )
    if m:
        return {
            "kind": "coord_distance",
            "p1": (_parse(m.group(1)), _parse(m.group(2))),
            "p2": (_parse(m.group(3)), _parse(m.group(4))),
        }

    m = re.match(
        r"^(?:midpoint|kituo)\s*(?:of)?\s*\(?\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)?\s*(?:and|na|,)\s*\(?\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)?$",
        text,
        flags=re.I,
    )
    if m:
        return {
            "kind": "coord_midpoint",
            "p1": (_parse(m.group(1)), _parse(m.group(2))),
            "p2": (_parse(m.group(3)), _parse(m.group(4))),
        }

    m = re.match(
        r"^(?:slope|mteremko)\s*(?:of|through)?\s*\(?\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)?\s*(?:and|na|,)\s*\(?\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)?$",
        text,
        flags=re.I,
    )
    if m:
        return {
            "kind": "coord_slope",
            "p1": (_parse(m.group(1)), _parse(m.group(2))),
            "p2": (_parse(m.group(3)), _parse(m.group(4))),
        }

    m = re.match(
        r"^(?:line|mstari)\s*(?:through|kupitia)?\s*\(?\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)?\s*(?:and|na|,)\s*\(?\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)?$",
        text,
        flags=re.I,
    )
    if m:
        return {
            "kind": "coord_line",
            "p1": (_parse(m.group(1)), _parse(m.group(2))),
            "p2": (_parse(m.group(3)), _parse(m.group(4))),
        }

    m = re.match(
        r"^(?:circle|duara)\s*(?:center|katikati)?\s*\(?\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)?\s*(?:radius|r)\s*=?\s*([-\d./]+)$",
        text,
        flags=re.I,
    )
    if m:
        return {
            "kind": "coord_circle",
            "center": (_parse(m.group(1)), _parse(m.group(2))),
            "r": _parse(m.group(3)),
        }

    if "distance" in low or "umbali" in low or "midpoint" in low or "slope" in low:
        pts = re.findall(r"\(\s*([-\d./]+)\s*,\s*([-\d./]+)\s*\)", text)
        if len(pts) >= 2:
            p1 = (_parse(pts[0][0]), _parse(pts[0][1]))
            p2 = (_parse(pts[1][0]), _parse(pts[1][1]))
            if "mid" in low or "kituo" in low:
                return {"kind": "coord_midpoint", "p1": p1, "p2": p2}
            if "slope" in low or "mteremko" in low:
                return {"kind": "coord_slope", "p1": p1, "p2": p2}
            if "line" in low or "mstari" in low:
                return {"kind": "coord_line", "p1": p1, "p2": p2}
            return {"kind": "coord_distance", "p1": p1, "p2": p2}
    return None


def explain_coord(question: str, task: dict, lang: str, t: Callable) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    kind = task["kind"]

    if kind == "coord_distance":
        (x1, y1), (x2, y2) = task["p1"], task["p2"]
        dist = sp.simplify(sp.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_distance')}")
        steps.append(f"         d = √[(x2-x1)^2 + (y2-y1)^2]")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         d = √[({_pretty(x2)}-{_pretty(x1)})^2 + ({_pretty(y2)}-{_pretty(y1)})^2] = {_pretty(dist)}")
        steps.append(f"\n{t(lang, 'answer')}: {_pretty(dist)}")
        return "\n".join(steps)

    if kind == "coord_midpoint":
        (x1, y1), (x2, y2) = task["p1"], task["p2"]
        mx = sp.simplify((x1 + x2) / 2)
        my = sp.simplify((y1 + y2) / 2)
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_midpoint')}")
        steps.append(f"         M = ((x1+x2)/2, (y1+y2)/2)")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         M = ({_pretty(mx)}, {_pretty(my)})")
        steps.append(f"\n{t(lang, 'answer')}: ({_pretty(mx)}, {_pretty(my)})")
        return "\n".join(steps)

    if kind == "coord_slope":
        (x1, y1), (x2, y2) = task["p1"], task["p2"]
        if sp.simplify(x2 - x1) == 0:
            steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_slope')}")
            steps.append(f"\n{t(lang, 'answer')}: undefined (vertical)")
            return "\n".join(steps)
        m = sp.simplify((y2 - y1) / (x2 - x1))
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_slope')}")
        steps.append(f"         m = (y2-y1)/(x2-x1)")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         m = {_pretty(m)}")
        steps.append(f"\n{t(lang, 'answer')}: {_pretty(m)}")
        return "\n".join(steps)

    if kind == "coord_line":
        (x1, y1), (x2, y2) = task["p1"], task["p2"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_line')}")
        if sp.simplify(x2 - x1) == 0:
            eq = f"x = {_pretty(x1)}"
        else:
            m = sp.simplify((y2 - y1) / (x2 - x1))
            c = sp.simplify(y1 - m * x1)
            eq = f"y = {_pretty(m)}·x + ({_pretty(c)})" if c != 0 else f"y = {_pretty(m)}·x"
            if m == 0:
                eq = f"y = {_pretty(y1)}"
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         {eq}")
        steps.append(f"\n{t(lang, 'answer')}: {eq}")
        return "\n".join(steps)

    if kind == "coord_circle":
        (h, k), r = task["center"], task["r"]
        eq = f"(x - {_pretty(h)})^2 + (y - {_pretty(k)})^2 = {_pretty(r)}^2"
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_circle')}")
        steps.append(f"         (x-h)^2 + (y-k)^2 = r^2")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        steps.append(f"         {eq}")
        steps.append(f"\n{t(lang, 'answer')}: {eq}")
        return "\n".join(steps)

    return f"{t(lang, 'parse_error', exc='coordinate')}"


# ---------- Functions ----------
def detect_function(text: str) -> dict | None:
    m = re.match(
        r"^(?:f|g|h)\s*\(\s*([A-Za-z])\s*\)\s*=\s*(.+?)\s*[;,]\s*(?:find|evaluate|hesabu|tathmini)?\s*(?:f|g|h)?\s*\(\s*(.+?)\s*\)$",
        text,
        flags=re.I | re.S,
    )
    if m:
        return {
            "kind": "func_eval",
            "var": m.group(1),
            "body": m.group(2).strip(),
            "value": m.group(3).strip(),
        }

    m = re.match(
        r"^f\s*\(\s*([A-Za-z])\s*\)\s*=\s*(.+)$",
        text.strip(),
        flags=re.I,
    )
    if m and "f(" not in m.group(2).lower():
        # definition only — simplify
        return {"kind": "func_def", "var": m.group(1), "body": m.group(2).strip()}

    m = re.match(
        r"^(?:evaluate|hesabu|tathmini)\s+f\s*\(\s*(.+?)\s*\)\s*(?:where|for|ikiwa)?\s*f\s*\(\s*([A-Za-z])\s*\)\s*=\s*(.+)$",
        text,
        flags=re.I | re.S,
    )
    if m:
        return {
            "kind": "func_eval",
            "var": m.group(2),
            "body": m.group(3).strip(),
            "value": m.group(1).strip(),
        }

    # f(x)=x^2+1; f(3)
    m = re.match(
        r"^f\s*\(\s*([A-Za-z])\s*\)\s*=\s*([^;]+);\s*f\s*\(\s*([^)]+)\s*\)$",
        text.strip(),
        flags=re.I,
    )
    if m:
        return {
            "kind": "func_eval",
            "var": m.group(1),
            "body": m.group(2).strip(),
            "value": m.group(3).strip(),
        }
    return None


def explain_function(question: str, task: dict, lang: str, t: Callable) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    var = sp.Symbol(task["var"])
    body = _parse(task["body"])

    if task["kind"] == "func_def":
        simplified = sp.simplify(body)
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_func')}")
        steps.append(f"         f({task['var']}) = {_pretty(body)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_simplify_f')}")
        steps.append(f"         {_pretty(simplified)}")
        steps.append(f"\n{t(lang, 'answer')}: f({task['var']}) = {_pretty(simplified)}")
        return "\n".join(steps)

    value = _parse(task["value"])
    result = sp.simplify(body.subs(var, value))
    steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_func')}")
    steps.append(f"         f({task['var']}) = {_pretty(body)}")
    steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_eval_f')}")
    steps.append(f"         f({_pretty(value)}) = {_pretty(body.subs(var, value))}")
    steps.append(f"{t(lang, 'step')} 3: {t(lang, 'topic_compute')}")
    steps.append(f"         {_pretty(result)}")
    steps.append(f"\n{t(lang, 'answer')}: {_pretty(result)}")
    return "\n".join(steps)


# ---------- Trigonometry ----------
def detect_trig(text: str) -> dict | None:
    low = text.lower().strip()
    if re.match(r"^(?:sin|cos|tan|sec|csc|cot)\s*\(", low):
        # evaluate
        try:
            expr = _parse(text.strip())
            return {"kind": "trig_eval", "expr": expr}
        except Exception:
            return None

    m = re.match(
        r"^(?:solve|tatua)\s+(sin|cos|tan)\s*\(\s*([A-Za-z])\s*\)\s*=\s*(.+)$",
        text.strip(),
        flags=re.I,
    )
    if m:
        return {
            "kind": "trig_solve",
            "fn": m.group(1).lower(),
            "var": m.group(2),
            "rhs": m.group(3).strip(),
        }

    if any(k in low for k in ("sin(", "cos(", "tan(", "trig")):
        try:
            # strip leading word trig:
            cleaned = re.sub(r"^(?:trig(?:onometry)?|hesabu)\s*[:：-]?\s*", "", text, flags=re.I)
            expr = _parse(cleaned)
            return {"kind": "trig_eval", "expr": expr}
        except Exception:
            return None
    return None


def explain_trig(question: str, task: dict, lang: str, t: Callable) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]

    if task["kind"] == "trig_eval":
        expr = task["expr"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_trig_eval')}")
        steps.append(f"         {_pretty(expr)}")
        simplified = sp.simplify(expr)
        numeric = sp.N(simplified)
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'simplify')}")
        steps.append(f"         {_pretty(simplified)}")
        steps.append(f"{t(lang, 'step')} 3: {t(lang, 'topic_compute')}")
        steps.append(f"         {_pretty(numeric)}")
        steps.append(f"\n{t(lang, 'answer')}: {_pretty(simplified)}" + (f" ≈ {_pretty(numeric)}" if simplified != numeric else ""))
        return "\n".join(steps)

    fn = task["fn"]
    var = sp.Symbol(task["var"])
    rhs = _parse(task["rhs"])
    left = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan}[fn](var)
    steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_trig_solve')}")
    steps.append(f"         {_pretty(left)} = {_pretty(rhs)}")
    sols = sp.solve(sp.Eq(left, rhs), var)
    steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
    if not sols:
        steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'no_solution')}")
    else:
        shown = ", ".join(_pretty(s) for s in sols)
        steps.append(f"         {task['var']} = {shown}")
        steps.append(f"\n{t(lang, 'answer')}: {task['var']} = {shown}")
    return "\n".join(steps)


# ---------- Linear programming ----------
def detect_linear_programming(text: str) -> dict | None:
    low = text.lower()
    if not any(k in low for k in ("maximize", "minimize", "max ", "min ", "lp:", "linear programming", "ongeza", "punguza")):
        return None

    sense = "max"
    if re.search(r"\b(min|minimize|punguza)\b", low):
        sense = "min"

    obj_m = re.search(
        r"(?:max(?:imize)?|min(?:imize)?|ongeza|punguza)\s+([^\n;]+)",
        text,
        flags=re.I,
    )
    if not obj_m:
        return None
    objective = obj_m.group(1).strip()
    objective = re.sub(r"^(?:z\s*=\s*)", "", objective, flags=re.I)

    cons = []
    for line in re.split(r"[\n;]+", text):
        line = line.strip()
        if not line or re.match(r"^(?:lp|max|min|maximize|minimize|ongeza|punguza|linear)", line, flags=re.I):
            # still allow constraint on same style lines with <=
            if not re.search(r"<=|>=|≤|≥", line):
                continue
        if re.search(r"<=|>=|≤|≥", line):
            cons.append(line.replace("≤", "<=").replace("≥", ">="))

    # Also pull trailing constraints after objective on same blob
    if not cons:
        rest = text[obj_m.end() :]
        for part in re.split(r"[\n;]+", rest):
            part = part.strip()
            if re.search(r"<=|>=|≤|≥", part):
                cons.append(part.replace("≤", "<=").replace("≥", ">="))

    if len(cons) < 1:
        return None
    return {"kind": "lp_2var", "sense": sense, "objective": objective, "constraints": cons}


def _parse_constraint(line: str):
    line = line.strip()
    m = re.match(r"^(.+?)(<=|>=|=)(.+)$", line)
    if not m:
        raise ValueError(line)
    left, op, right = m.group(1), m.group(2), m.group(3)
    return _parse(left), op, _parse(right)


def explain_lp(question: str, task: dict, lang: str, t: Callable) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    x, y = sp.symbols("x y", real=True)
    local = {**SAFE, "x": x, "y": y}

    def parse_xy(text: str):
        return parse_expr(
            text.replace("^", "**"),
            local_dict=local,
            transformations=TRANSFORMATIONS,
            evaluate=True,
        )

    obj = parse_xy(task["objective"])
    sense = task["sense"]

    steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_lp_obj')}")
    steps.append(f"         {'Maximize' if sense == 'max' else 'Minimize'} Z = {_pretty(obj)}")
    steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_lp_cons')}")

    parsed_cons = []
    for c in task["constraints"]:
        line = c.strip().replace("≤", "<=").replace("≥", ">=")
        m = re.match(r"^(.+?)(<=|>=|=)(.+)$", line)
        if not m:
            continue
        left, op, right = parse_xy(m.group(1)), m.group(2), parse_xy(m.group(3))
        steps.append(f"         {_pretty(left)} {op} {_pretty(right)}")
        parsed_cons.append((left, op, right))

    lines = [sp.Eq(sp.simplify(left - right), 0) for left, op, right in parsed_cons]
    lines.append(sp.Eq(x, 0))
    lines.append(sp.Eq(y, 0))

    def feasible(s: dict) -> bool:
        try:
            xv = float(sp.N(s[x]))
            yv = float(sp.N(s[y]))
        except Exception:
            return False
        if xv < -1e-8 or yv < -1e-8:
            return False
        for left, op, right in parsed_cons:
            delta = float(sp.N(sp.simplify(left.subs(s) - right.subs(s))))
            if op == "<=" and delta > 1e-6:
                return False
            if op == ">=" and delta < -1e-6:
                return False
            if op == "=" and abs(delta) > 1e-6:
                return False
        return True

    steps.append(f"{t(lang, 'step')} 3: {t(lang, 'topic_lp_corner')}")
    candidates = []
    for a, b in itertools.combinations(lines, 2):
        try:
            sols = sp.solve([a, b], [x, y], dict=True)
        except Exception:
            continue
        for s in sols:
            if x not in s or y not in s:
                continue
            if not feasible(s):
                continue
            z = sp.simplify(obj.subs(s))
            candidates.append((s[x], s[y], z))
            steps.append(
                f"         ({_pretty(s[x])}, {_pretty(s[y])}) → Z = {_pretty(z)}"
            )

    uniq = {}
    for xv, yv, z in candidates:
        try:
            key = (round(float(sp.N(xv)), 8), round(float(sp.N(yv)), 8))
        except Exception:
            key = (str(xv), str(yv))
        uniq[key] = (xv, yv, z)
    candidates = list(uniq.values())

    steps.append(f"{t(lang, 'step')} 4: {t(lang, 'topic_lp_best')}")
    if not candidates:
        steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'no_solution')}")
        return "\n".join(steps)

    def zkey(item):
        return float(sp.N(item[2]))

    best = max(candidates, key=zkey) if sense == "max" else min(candidates, key=zkey)
    steps.append(
        f"         x = {_pretty(best[0])}, y = {_pretty(best[1])}, Z = {_pretty(best[2])}"
    )
    steps.append(
        f"\n{t(lang, 'answer')}: x = {_pretty(best[0])}, y = {_pretty(best[1])}, Z = {_pretty(best[2])}"
    )
    return "\n".join(steps)


# ---------- Everyday word problems ----------
def detect_word_problem(text: str) -> dict | None:
    low = text.lower()
    # Sum & difference of two numbers
    m = re.search(
        r"(?:sum|jumla).*?(?:is|=)\s*([-\d.]+).*(?:difference|tofauti).*?(?:is|=)\s*([-\d.]+)",
        low,
        flags=re.S,
    )
    if m:
        return {
            "kind": "word_sum_diff",
            "sum": float(m.group(1)),
            "diff": float(m.group(2)),
        }
    m = re.search(
        r"(?:difference|tofauti).*?(?:is|=)\s*([-\d.]+).*(?:sum|jumla).*?(?:is|=)\s*([-\d.]+)",
        low,
        flags=re.S,
    )
    if m:
        return {
            "kind": "word_sum_diff",
            "sum": float(m.group(2)),
            "diff": float(m.group(1)),
        }

    # percent: what is p% of n / p% of n
    m = re.search(
        r"(?:what\s+is\s+)?([-\d.]+)\s*%\s*(?:of|ya)\s*([-\d.]+)",
        low,
    )
    if m:
        return {"kind": "word_percent", "p": float(m.group(1)), "n": float(m.group(2))}

    # speed = distance / time
    m = re.search(
        r"(?:distance|umbali)\s*(?:is|=)?\s*([-\d.]+).*(?:time|muda)\s*(?:is|=)?\s*([-\d.]+)",
        low,
        flags=re.S,
    )
    if m and any(k in low for k in ("speed", "kasi", "velocity")):
        return {
            "kind": "word_speed",
            "distance": float(m.group(1)),
            "time": float(m.group(2)),
        }
    m = re.search(
        r"(?:speed|kasi)\s*(?:is|=)?\s*([-\d.]+).*(?:time|muda)\s*(?:is|=)?\s*([-\d.]+)",
        low,
        flags=re.S,
    )
    if m and any(k in low for k in ("distance", "umbali", "how far")):
        return {
            "kind": "word_distance",
            "speed": float(m.group(1)),
            "time": float(m.group(2)),
        }

    # simple age: A is n years older than B; sum is s
    m = re.search(
        r"(?:older|mkubwa).*?([-\d.]+).*?(?:sum|jumla).*?([-\d.]+)",
        low,
        flags=re.S,
    )
    if m and any(k in low for k in ("age", "umri", "years")):
        return {
            "kind": "word_age",
            "older_by": float(m.group(1)),
            "sum": float(m.group(2)),
        }

    # cost: n items at p each
    m = re.search(
        r"([-\d.]+)\s*(?:items?|vitu|books?|apples?|orange).*?(?:cost|bei|price).*?([-\d.]+)",
        low,
        flags=re.S,
    )
    if m:
        return {
            "kind": "word_cost",
            "n": float(m.group(1)),
            "price": float(m.group(2)),
        }

    return None


def explain_word(question: str, task: dict, lang: str, t: Callable) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    kind = task["kind"]
    steps.append(f"{t(lang, 'step')} 1: {t(lang, 'topic_word_model')}")

    if kind == "word_sum_diff":
        s, d = task["sum"], task["diff"]
        steps.append(f"         x + y = {s}")
        steps.append(f"         x - y = {d}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        x = (s + d) / 2
        y = (s - d) / 2
        steps.append(f"         x = ({s}+{d})/2 = {x}")
        steps.append(f"         y = ({s}-{d})/2 = {y}")
        steps.append(f"\n{t(lang, 'answer')}: x = {x}, y = {y}")
        return "\n".join(steps)

    if kind == "word_percent":
        p, n = task["p"], task["n"]
        steps.append(f"         ({p}/100) · {n}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        val = p * n / 100
        steps.append(f"         {val}")
        steps.append(f"\n{t(lang, 'answer')}: {val}")
        return "\n".join(steps)

    if kind == "word_speed":
        dist, time = task["distance"], task["time"]
        steps.append(f"         speed = distance / time = {dist} / {time}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        val = dist / time
        steps.append(f"         {val}")
        steps.append(f"\n{t(lang, 'answer')}: {val}")
        return "\n".join(steps)

    if kind == "word_distance":
        speed, time = task["speed"], task["time"]
        steps.append(f"         distance = speed · time = {speed} · {time}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        val = speed * time
        steps.append(f"         {val}")
        steps.append(f"\n{t(lang, 'answer')}: {val}")
        return "\n".join(steps)

    if kind == "word_age":
        older, s = task["older_by"], task["sum"]
        steps.append(f"         A = B + {older}")
        steps.append(f"         A + B = {s}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        b = (s - older) / 2
        a = b + older
        steps.append(f"         B = {b}, A = {a}")
        steps.append(f"\n{t(lang, 'answer')}: A = {a}, B = {b}")
        return "\n".join(steps)

    if kind == "word_cost":
        n, price = task["n"], task["price"]
        steps.append(f"         total = {n} · {price}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'topic_compute')}")
        val = n * price
        steps.append(f"         {val}")
        steps.append(f"\n{t(lang, 'answer')}: {val}")
        return "\n".join(steps)

    return f"{t(lang, 'parse_error', exc='word')}"
