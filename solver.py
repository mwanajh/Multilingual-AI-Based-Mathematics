"""Multilingual math solver — Kiswahili, English, and Arabic explanations."""

from __future__ import annotations

import re

import sympy as sp
from linear_algebra import detect_linear_algebra, explain_linear_algebra
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)
from topics_extra import TOPIC_MESSAGES, detect_extra, explain_extra


TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)
SAFE_LOCALS = {
    "sqrt": sp.sqrt,
    "cbrt": sp.cbrt,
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
    "oo": sp.oo,
    "inf": sp.oo,
    "diff": sp.diff,
    "Derivative": sp.Derivative,
    "integrate": sp.integrate,
    "Integral": sp.Integral,
    "limit": sp.limit,
    "Limit": sp.Limit,
    "binomial": sp.binomial,
    "factorial": sp.factorial,
    "gcd": sp.gcd,
    "lcm": sp.lcm,
    "fibonacci": sp.fibonacci,
    "fib": sp.fibonacci,
    "Mod": sp.Mod,
    "mod": sp.Mod,
    "summation": sp.summation,
}

MESSAGES = {
    "sw": {
        "empty": "Tafadhali andika swali la hesabu.",
        "incomplete": "Equation haijakamilika. Mfano: 2x - 1 = 5",
        "question": "Swali",
        "step": "Hatua",
        "answer": "Jibu",
        "solution": "Suluhisho",
        "check": "Ukaguzi",
        "true": "Kweli",
        "false": "Si kweli",
        "no_solution": "Hakuna suluhisho",
        "no_valid": "Hakuna suluhisho halali lililopatikana.",
        "clear_frac": "Ondoa sehemu kwa kuzidisha na denominator.",
        "becomes": "equation inakuwa",
        "expand_zero": "Panua na rahisisha (sawa na sifuri).",
        "write_zero": "Andika equation kama usemi = 0.",
        "quadratic": "Hii ni quadratic: a·{var}^2 + b·{var} + c = 0 ambapo a = {a}, b = {b}, c = {c}.",
        "factor": "Factor (gawa vipengele).",
        "no_var_check": "Hakuna variable — angalia kama equation ni kweli.",
        "solve_linear": "Tatua kwa {var} (linear equation).",
        "solve_poly": "Tatua polynomial ya degree {degree}.",
        "solve_multi": "Kuna variables {names} — natatua equation moja.",
        "solve_eq": "Tatua equation.",
        "substitute": "badilisha",
        "system_count": "Una mfumo wa equations {n}.",
        "system_method": "Tumia elimination / substitution kutatua simultaneous equations.",
        "system_check": "Thibitisha suluhisho katika kila equation.",
        "system_infinite": "Kuna suluhisho nyingi (dependent system).",
        "solve_vars": "Tatua kwa variables: {names}.",
        "need_eq": "Kila equation inahitaji '='",
        "eval_expr": "Hesabu usemi.",
        "expand": "Panua (expand).",
        "factor_expr": "Factor.",
        "simplify": "Rahisisha.",
        "simplified_expr": "Usemi uliorahisishwa.",
        "calc_identify_diff": "Tambua derivative: tofautisha kwa heshima ya {var}.",
        "calc_identify_int": "Tambua integral isiyo na mipaka kwa heshima ya {var}.",
        "calc_identify_def": "Tambua integral yenye mipaka kutoka {a} hadi {b} kwa {var}.",
        "calc_identify_lim": "Tambua limit ya usemi wakati {var} → {point}.",
        "calc_apply_diff": "Tumia sheria za differentiation.",
        "calc_apply_int": "Tumia sheria za integration.",
        "calc_apply_def": "Pata antiderivative, kisha tathmini F({b}) - F({a}).",
        "calc_apply_lim": "Hesabu limit (rahisha kisha badilisha au tumia kanuni husika).",
        "calc_simplify": "Rahisisha jibu.",
        "calc_plus_c": "+ C (constant of integration)",
        "disc_comb": "Hii ni combination: C(n, k) = n! / (k!(n-k)!).",
        "disc_perm": "Hii ni permutation: P(n, k) = n! / (n-k)!.",
        "disc_fact": "Hesabu factorial: n! = 1·2·...·n.",
        "disc_gcd": "GCD ni divisor mkubwa wa pamoja.",
        "disc_lcm": "LCM ni multiple ndogo ya pamoja.",
        "disc_mod": "Modular arithmetic: baki baada ya kugawa.",
        "disc_prime": "Angalia kama namba ni prime.",
        "disc_fib": "Fibonacci: F(0)=0, F(1)=1, F(n)=F(n-1)+F(n-2).",
        "disc_sum": "Hesabu summation (jumla).",
        "disc_set": "Fanya operesheni ya set.",
        "disc_powmod": "Modular exponentiation: a^b mod m.",
        "disc_compute": "Hesabu thamani.",
        "disc_yes": "Ndiyo (prime)",
        "disc_no": "Hapana (si prime)",
        "la_identify": "Andika matrix / vectors husika.",
        "la_show": "Onyesha matrix.",
        "la_det": "Hesabu determinant.",
        "la_inv": "Hesabu inverse ya matrix.",
        "la_transpose": "Hesabu transpose A^T.",
        "la_rank": "Hesabu rank ya matrix.",
        "la_rref": "Punguza hadi reduced row echelon form (RREF).",
        "la_trace": "Hesabu trace (jumla ya diagonal).",
        "la_null": "Pata nullspace (kernel) ya A.",
        "la_null_trivial": "Nullspace ni trivial: {0} tu.",
        "la_eigen": "Pata eigenvalues.",
        "la_eigenvects": "Pata eigenvectors.",
        "la_binop": "Fanya operesheni ya matrices.",
        "la_solve": "Tatua mfumo Ax = b.",
        "la_solve_compute": "Tumia elimination / matrix solve.",
        "la_no_unique": "Hakuna suluhisho la kipekee (singular au inconsistent).",
        "la_singular": "Matrix ni singular (det=0), haina inverse.",
        "la_dot": "Hesabu dot product.",
        "la_cross": "Hesabu cross product.",
        "parse_error": (
            "Samahani, nimeshindwa kuelewa swali hilo.\n"
            "Jaribu mfano kama:\n"
            "  • det([[1,2],[3,4]])\n"
            "  • inv([[1,2],[3,4]])\n"
            "  • [[1,2],[3,4]] * [[0,1],[1,0]]\n"
            "  • solve([[2,1],[1,1]], [5,3])\n"
            "  • C(10, 3) au d/dx(x^3)\n"
            "\n(Maelezo ya hitilafu: {exc})"
        ),
    },
    "en": {
        "empty": "Please enter a math problem.",
        "incomplete": "Incomplete equation. Example: 2x - 1 = 5",
        "question": "Problem",
        "step": "Step",
        "answer": "Answer",
        "solution": "Solution",
        "check": "Check",
        "true": "True",
        "false": "False",
        "no_solution": "No solution",
        "no_valid": "No valid solution was found.",
        "clear_frac": "Clear fractions by multiplying through by the denominator.",
        "becomes": "the equation becomes",
        "expand_zero": "Expand and simplify (set equal to zero).",
        "write_zero": "Rewrite the equation as an expression = 0.",
        "quadratic": "This is quadratic: a·{var}^2 + b·{var} + c = 0 where a = {a}, b = {b}, c = {c}.",
        "factor": "Factor the expression.",
        "no_var_check": "No variable — check whether the equation is true.",
        "solve_linear": "Solve for {var} (linear equation).",
        "solve_poly": "Solve the degree-{degree} polynomial.",
        "solve_multi": "Variables present: {names} — solving the single equation.",
        "solve_eq": "Solve the equation.",
        "substitute": "substitute",
        "system_count": "You have a system of {n} equations.",
        "system_method": "Use elimination / substitution to solve the simultaneous equations.",
        "system_check": "Verify the solution in every equation.",
        "system_infinite": "Infinitely many solutions (dependent system).",
        "solve_vars": "Solve for variables: {names}.",
        "need_eq": "Each equation needs '='",
        "eval_expr": "Evaluate the expression.",
        "expand": "Expand.",
        "factor_expr": "Factor.",
        "simplify": "Simplify.",
        "simplified_expr": "Simplified expression.",
        "calc_identify_diff": "Identify the derivative: differentiate with respect to {var}.",
        "calc_identify_int": "Identify the indefinite integral with respect to {var}.",
        "calc_identify_def": "Identify the definite integral from {a} to {b} in {var}.",
        "calc_identify_lim": "Identify the limit of the expression as {var} → {point}.",
        "calc_apply_diff": "Apply differentiation rules.",
        "calc_apply_int": "Apply integration rules.",
        "calc_apply_def": "Find the antiderivative, then evaluate F({b}) - F({a}).",
        "calc_apply_lim": "Compute the limit (simplify, then substitute or use a limit rule).",
        "calc_simplify": "Simplify the result.",
        "calc_plus_c": "+ C (constant of integration)",
        "disc_comb": "This is a combination: C(n, k) = n! / (k!(n-k)!) .",
        "disc_perm": "This is a permutation: P(n, k) = n! / (n-k)! .",
        "disc_fact": "Compute the factorial: n! = 1·2·...·n.",
        "disc_gcd": "GCD is the greatest common divisor.",
        "disc_lcm": "LCM is the least common multiple.",
        "disc_mod": "Modular arithmetic: remainder after division.",
        "disc_prime": "Check whether the number is prime.",
        "disc_fib": "Fibonacci: F(0)=0, F(1)=1, F(n)=F(n-1)+F(n-2).",
        "disc_sum": "Evaluate the summation.",
        "disc_set": "Perform the set operation.",
        "disc_powmod": "Modular exponentiation: a^b mod m.",
        "disc_compute": "Compute the value.",
        "disc_yes": "Yes (prime)",
        "disc_no": "No (not prime)",
        "la_identify": "Write down the relevant matrix / vectors.",
        "la_show": "Display the matrix.",
        "la_det": "Compute the determinant.",
        "la_inv": "Compute the matrix inverse.",
        "la_transpose": "Compute the transpose A^T.",
        "la_rank": "Compute the matrix rank.",
        "la_rref": "Reduce to reduced row echelon form (RREF).",
        "la_trace": "Compute the trace (sum of diagonal entries).",
        "la_null": "Find the nullspace (kernel) of A.",
        "la_null_trivial": "Nullspace is trivial: only {0}.",
        "la_eigen": "Find the eigenvalues.",
        "la_eigenvects": "Find the eigenvectors.",
        "la_binop": "Perform the matrix operation.",
        "la_solve": "Solve the linear system Ax = b.",
        "la_solve_compute": "Use elimination / matrix solve.",
        "la_no_unique": "No unique solution (singular or inconsistent).",
        "la_singular": "Matrix is singular (det=0), so it has no inverse.",
        "la_dot": "Compute the dot product.",
        "la_cross": "Compute the cross product.",
        "parse_error": (
            "Sorry, I could not understand that problem.\n"
            "Try examples like:\n"
            "  • det([[1,2],[3,4]])\n"
            "  • inv([[1,2],[3,4]])\n"
            "  • [[1,2],[3,4]] * [[0,1],[1,0]]\n"
            "  • solve([[2,1],[1,1]], [5,3])\n"
            "  • C(10, 3) or d/dx(x^3)\n"
            "\n(Error detail: {exc})"
        ),
    },
    "zh": {
        "empty": "请输入一道数学题。",
        "incomplete": "等式不完整。例如：2x - 1 = 5",
        "question": "题目",
        "step": "步骤",
        "answer": "答案",
        "solution": "解",
        "check": "检验",
        "true": "成立",
        "false": "不成立",
        "no_solution": "无解",
        "no_valid": "未找到有效解。",
        "clear_frac": "两边同乘分母，去掉分数。",
        "becomes": "方程变为",
        "expand_zero": "展开并化简（等于零）。",
        "write_zero": "把方程改写成表达式 = 0。",
        "quadratic": "这是一元二次方程：a·{var}^2 + b·{var} + c = 0，其中 a = {a}，b = {b}，c = {c}。",
        "factor": "因式分解。",
        "no_var_check": "没有未知数 — 检查等式是否成立。",
        "solve_linear": "解出 {var}（一次方程）。",
        "solve_poly": "解 {degree} 次多项式方程。",
        "solve_multi": "含有未知数 {names} — 解这个方程。",
        "solve_eq": "解方程。",
        "substitute": "代入",
        "system_count": "这是一个含 {n} 个方程的方程组。",
        "system_method": "用消元法/代入法解联立方程。",
        "system_check": "把解代回每个方程检验。",
        "system_infinite": "有无穷多解（相关方程组）。",
        "solve_vars": "解未知数：{names}。",
        "need_eq": "每个方程都需要 '='",
        "eval_expr": "计算表达式。",
        "expand": "展开。",
        "factor_expr": "因式分解。",
        "simplify": "化简。",
        "simplified_expr": "化简后的表达式。",
        "calc_identify_diff": "识别导数：对 {var} 求导。",
        "calc_identify_int": "识别关于 {var} 的不定积分。",
        "calc_identify_def": "识别从 {a} 到 {b} 关于 {var} 的定积分。",
        "calc_identify_lim": "识别当 {var} → {point} 时的极限。",
        "calc_apply_diff": "应用求导法则。",
        "calc_apply_int": "应用积分法则。",
        "calc_apply_def": "先求原函数，再计算 F({b}) - F({a})。",
        "calc_apply_lim": "计算极限（化简后代入，或使用极限法则）。",
        "calc_simplify": "化简结果。",
        "calc_plus_c": "+ C（积分常数）",
        "disc_comb": "这是组合数：C(n, k) = n! / (k!(n-k)!) 。",
        "disc_perm": "这是排列数：P(n, k) = n! / (n-k)! 。",
        "disc_fact": "计算阶乘：n! = 1·2·...·n。",
        "disc_gcd": "GCD 是最大公约数。",
        "disc_lcm": "LCM 是最小公倍数。",
        "disc_mod": "模运算：求余数。",
        "disc_prime": "判断该数是否为质数。",
        "disc_fib": "斐波那契：F(0)=0，F(1)=1，F(n)=F(n-1)+F(n-2)。",
        "disc_sum": "计算求和。",
        "disc_set": "进行集合运算。",
        "disc_powmod": "模幂运算：a^b mod m。",
        "disc_compute": "计算结果。",
        "disc_yes": "是（质数）",
        "disc_no": "否（不是质数）",
        "la_identify": "写出相关矩阵/向量。",
        "la_show": "显示矩阵。",
        "la_det": "计算行列式。",
        "la_inv": "计算矩阵的逆。",
        "la_transpose": "计算转置 A^T。",
        "la_rank": "计算矩阵的秩。",
        "la_rref": "化为行最简形（RREF）。",
        "la_trace": "计算迹（对角线元素之和）。",
        "la_null": "求 A 的零空间（核）。",
        "la_null_trivial": "零空间是平凡的：只有 {0}。",
        "la_eigen": "求特征值。",
        "la_eigenvects": "求特征向量。",
        "la_binop": "进行矩阵运算。",
        "la_solve": "解线性方程组 Ax = b。",
        "la_solve_compute": "使用消元法/矩阵求解。",
        "la_no_unique": "没有唯一解（奇异或不一致）。",
        "la_singular": "矩阵奇异（det=0），没有逆矩阵。",
        "la_dot": "计算点积。",
        "la_cross": "计算叉积。",
        "parse_error": (
            "抱歉，无法理解这道题。\n"
            "可以试试这些例子：\n"
            "  • det([[1,2],[3,4]])\n"
            "  • inv([[1,2],[3,4]])\n"
            "  • [[1,2],[3,4]] * [[0,1],[1,0]]\n"
            "  • solve([[2,1],[1,1]], [5,3])\n"
            "  • C(10, 3) 或 d/dx(x^3)\n"
            "\n（错误详情：{exc}）"
        ),
        "none_vars": "(无)",
    },
    "ar": {
        "empty": "يرجى إدخال مسألة رياضية.",
        "incomplete": "المعادلة غير مكتملة. مثال: 2x - 1 = 5",
        "question": "المسألة",
        "step": "خطوة",
        "answer": "الجواب",
        "solution": "الحل",
        "check": "التحقق",
        "true": "صحيح",
        "false": "خطأ",
        "no_solution": "لا يوجد حل",
        "no_valid": "لم يُعثر على حل صالح.",
        "clear_frac": "أزل الكسور بضرب الطرفين في المقام.",
        "becomes": "تصبح المعادلة",
        "expand_zero": "وسّع وبسّط (ساوِ بالصفر).",
        "write_zero": "أعد كتابة المعادلة على شكل تعبير = 0.",
        "quadratic": "هذه معادلة تربيعية: a·{var}^2 + b·{var} + c = 0 حيث a = {a}، b = {b}، c = {c}.",
        "factor": "حلّل العبارة إلى عوامل.",
        "no_var_check": "لا يوجد مجهول — تحقق مما إذا كانت المعادلة صحيحة.",
        "solve_linear": "حلّ بالنسبة إلى {var} (معادلة خطية).",
        "solve_poly": "حلّ المعادلة متعددة الحدود من الدرجة {degree}.",
        "solve_multi": "المجاهيل الموجودة: {names} — حل المعادلة الواحدة.",
        "solve_eq": "حلّ المعادلة.",
        "substitute": "عوّض",
        "system_count": "لديك نظام من {n} معادلات.",
        "system_method": "استخدم الحذف / التعويض لحل المعادلات الآنية.",
        "system_check": "تحقق من الحل في كل معادلة.",
        "system_infinite": "عدد لا نهائي من الحلول (نظام مرتبط).",
        "solve_vars": "حلّ للمجاهيل: {names}.",
        "need_eq": "كل معادلة تحتاج إلى '='",
        "eval_expr": "احسب قيمة العبارة.",
        "expand": "وسّع.",
        "factor_expr": "حلّل إلى عوامل.",
        "simplify": "بسّط.",
        "simplified_expr": "العبارة المبسّطة.",
        "calc_identify_diff": "تعرّف على المشتقة: اشتق بالنسبة إلى {var}.",
        "calc_identify_int": "تعرّف على التكامل غير المحدود بالنسبة إلى {var}.",
        "calc_identify_def": "تعرّف على التكامل المحدود من {a} إلى {b} بالنسبة إلى {var}.",
        "calc_identify_lim": "تعرّف على النهاية عندما {var} → {point}.",
        "calc_apply_diff": "طبّق قواعد الاشتقاق.",
        "calc_apply_int": "طبّق قواعد التكامل.",
        "calc_apply_def": "أوجد الدالة الأصلية ثم احسب F({b}) - F({a}).",
        "calc_apply_lim": "احسب النهاية (بسّط ثم عوّض أو استخدم قاعدة النهاية).",
        "calc_simplify": "بسّط الناتج.",
        "calc_plus_c": "+ C (ثابت التكامل)",
        "disc_comb": "هذا توافيق: C(n, k) = n! / (k!(n-k)!) .",
        "disc_perm": "هذا تباديل: P(n, k) = n! / (n-k)! .",
        "disc_fact": "احسب المضروب: n! = 1·2·...·n.",
        "disc_gcd": "GCD هو القاسم المشترك الأكبر.",
        "disc_lcm": "LCM هو المضاعف المشترك الأصغر.",
        "disc_mod": "حساب المقياس: باقي القسمة.",
        "disc_prime": "تحقق مما إذا كان العدد أوليًا.",
        "disc_fib": "فيبوناتشي: F(0)=0، F(1)=1، F(n)=F(n-1)+F(n-2).",
        "disc_sum": "احسب المجموع.",
        "disc_set": "نفّذ عملية المجموعات.",
        "disc_powmod": "الأس المقياسي: a^b mod m.",
        "disc_compute": "احسب القيمة.",
        "disc_yes": "نعم (أولي)",
        "disc_no": "لا (ليس أوليًا)",
        "la_identify": "اكتب المصفوفة / المتجهات ذات الصلة.",
        "la_show": "اعرض المصفوفة.",
        "la_det": "احسب المحدّد.",
        "la_inv": "احسب معكوس المصفوفة.",
        "la_transpose": "احسب المنقول A^T.",
        "la_rank": "احسب رتبة المصفوفة.",
        "la_rref": "حوّل إلى صيغة الصفوف المختزلة (RREF).",
        "la_trace": "احسب الأثر (مجموع عناصر القطر).",
        "la_null": "أوجد الفضاء الصفري (النواة) لـ A.",
        "la_null_trivial": "الفضاء الصفري تافه: فقط {0}.",
        "la_eigen": "أوجد القيم الذاتية.",
        "la_eigenvects": "أوجد المتجهات الذاتية.",
        "la_binop": "نفّذ عملية المصفوفات.",
        "la_solve": "حلّ النظام الخطي Ax = b.",
        "la_solve_compute": "استخدم الحذف / حل المصفوفات.",
        "la_no_unique": "لا يوجد حل وحيد (شاذة أو غير متسقة).",
        "la_singular": "المصفوفة شاذة (det=0)، لذا لا معكوس لها.",
        "la_dot": "احسب الجداء النقطي.",
        "la_cross": "احسب الجداء الاتجاهي.",
        "parse_error": (
            "عذرًا، لم أفهم هذه المسألة.\n"
            "جرّب أمثلة مثل:\n"
            "  • det([[1,2],[3,4]])\n"
            "  • inv([[1,2],[3,4]])\n"
            "  • [[1,2],[3,4]] * [[0,1],[1,0]]\n"
            "  • solve([[2,1],[1,1]], [5,3])\n"
            "  • C(10, 3) أو d/dx(x^3)\n"
            "\n(تفاصيل الخطأ: {exc})"
        ),
        "none_vars": "(لا يوجد)",
    },
}

# Shared fallback labels for empty variable lists
MESSAGES["sw"]["none_vars"] = "(hakuna)"
MESSAGES["en"]["none_vars"] = "(none)"

for _lang, _bundle in TOPIC_MESSAGES.items():
    if _lang in MESSAGES:
        MESSAGES[_lang].update(_bundle)


def t(lang: str, key: str, **kwargs) -> str:
    bundle = MESSAGES.get(lang, MESSAGES["sw"])
    text = bundle.get(key, MESSAGES["sw"][key])
    return text.format(**kwargs) if kwargs else text


def normalize_lang(lang: str | None) -> str:
    lang = (lang or "sw").lower().strip()
    if lang.startswith("en"):
        return "en"
    if lang.startswith("ar") or lang in {"arabic", "عربي", "العربية"}:
        return "ar"
    return "sw"


def pretty(expr) -> str:
    if isinstance(expr, (list, tuple)):
        return ", ".join(pretty(item) for item in expr)
    if isinstance(expr, dict):
        return ", ".join(f"{pretty(k)} = {pretty(v)}" for k, v in expr.items())
    return str(expr).replace("**", "^").replace("*", "·")


def prepare(raw: str) -> str:
    text = raw.strip()
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-")
    text = text.replace("^", "**")
    text = text.replace("∞", "oo").replace("∫", "integrate")
    text = re.sub(r"√\s*\(([^)]+)\)", r"sqrt(\1)", text)
    text = re.sub(r"√(\d+(?:\.\d+)?)", r"sqrt(\1)", text)
    return text


def default_variable(expr) -> sp.Symbol:
    symbols = detect_symbols(expr)
    preferred = [s for s in symbols if s.name in {"x", "y", "t", "u", "v"}]
    if preferred:
        return preferred[0]
    if symbols:
        return symbols[0]
    return sp.Symbol("x")


def parse_bound(text: str):
    text = text.strip().lower()
    if text in {"oo", "inf", "+oo", "+inf", "infinity"}:
        return sp.oo
    if text in {"-oo", "-inf", "-infinity"}:
        return -sp.oo
    return parse_math(text)


def detect_calculus(raw: str) -> dict | None:
    """Parse common calculus request forms into a structured task."""
    text = prepare(raw)
    lowered = text.lower().strip()

    # d/dx(...), d2/dx2(...), ∂/∂x(...)
    m = re.match(
        r"^(?:d\s*\^?\s*(\d+)?\s*/\s*d([a-zA-Z])\s*\^?\s*\d*|∂\s*/\s*∂([a-zA-Z]))\s*(?:\((.+)\)|(.+))$",
        text,
        flags=re.I | re.S,
    )
    if m:
        order = int(m.group(1) or 1)
        var_name = m.group(2) or m.group(3)
        expr_raw = (m.group(4) or m.group(5) or "").strip()
        if expr_raw:
            return {
                "kind": "diff",
                "expr": parse_math(expr_raw),
                "var": sp.Symbol(var_name),
                "order": order,
            }

    # derivative of f [wrt/with respect to x]
    m = re.match(
        r"^(?:derivative|differentiate|toa\s*derivative)\s+(?:of\s+)?(.+?)(?:\s+(?:wrt|with\s+respect\s+to|kwa)\s+([a-zA-Z]))?$",
        lowered,
        flags=re.I | re.S,
    )
    if m:
        expr = parse_math(prepare(m.group(1)))
        var = sp.Symbol(m.group(2)) if m.group(2) else default_variable(expr)
        return {"kind": "diff", "expr": expr, "var": var, "order": 1}

    # diff(f, x) or diff(f, x, 2) or diff(f)
    m = re.match(r"^diff\s*\((.+)\)$", text, flags=re.I | re.S)
    if m:
        inner = m.group(1)
        parts = [p.strip() for p in _split_args(inner)]
        expr = parse_math(parts[0])
        if len(parts) >= 2 and re.fullmatch(r"[a-zA-Z]", parts[1]):
            var = sp.Symbol(parts[1])
            order = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
        else:
            var = default_variable(expr)
            order = 1
        return {"kind": "diff", "expr": expr, "var": var, "order": order}

    # limit(f, x, a) / limit(f, x, a, dir)
    m = re.match(r"^limit\s*\((.+)\)$", text, flags=re.I | re.S)
    if m:
        parts = [p.strip() for p in _split_args(m.group(1))]
        if len(parts) >= 3:
            expr = parse_math(parts[0])
            var = sp.Symbol(parts[1])
            point = parse_bound(parts[2])
            direction = parts[3] if len(parts) >= 4 else "+"
            return {
                "kind": "limit",
                "expr": expr,
                "var": var,
                "point": point,
                "dir": direction,
            }

    # lim x->0 sin(x)/x   OR  lim x->0 of sin(x)/x
    m = re.match(
        r"^lim(?:it)?\s+([a-zA-Z])\s*(?:->|→|=)\s*([^\s]+)\s+(?:of\s+)?(.+)$",
        text,
        flags=re.I | re.S,
    )
    if m:
        return {
            "kind": "limit",
            "expr": parse_math(m.group(3)),
            "var": sp.Symbol(m.group(1)),
            "point": parse_bound(m.group(2)),
            "dir": "+",
        }

    # integrate(f, x) / integrate(f, (x,a,b)) / integrate(f)
    m = re.match(r"^(?:integrate|integral)\s*\((.+)\)$", text, flags=re.I | re.S)
    if m:
        parts = [p.strip() for p in _split_args(m.group(1))]
        expr = parse_math(parts[0])
        if len(parts) >= 2:
            second = parts[1]
            tup = re.match(
                r"^\(\s*([a-zA-Z])\s*,\s*(.+?)\s*,\s*(.+?)\s*\)$",
                second,
            )
            if tup:
                return {
                    "kind": "definite",
                    "expr": expr,
                    "var": sp.Symbol(tup.group(1)),
                    "a": parse_bound(tup.group(2)),
                    "b": parse_bound(tup.group(3)),
                }
            if re.fullmatch(r"[a-zA-Z]", second):
                return {
                    "kind": "integral",
                    "expr": expr,
                    "var": sp.Symbol(second),
                }
        return {
            "kind": "integral",
            "expr": expr,
            "var": default_variable(expr),
        }

    # integrate f dx / integral of f dx / ∫ f dx
    m = re.match(
        r"^(?:integrate|integral(?:\s+of)?)\s+(.+?)(?:\s+d([a-zA-Z]))?$",
        lowered,
        flags=re.I | re.S,
    )
    if m and "from" not in lowered:
        expr = parse_math(prepare(m.group(1)))
        var = sp.Symbol(m.group(2)) if m.group(2) else default_variable(expr)
        return {"kind": "integral", "expr": expr, "var": var}

    # integrate f from a to b [dx]
    m = re.match(
        r"^(?:integrate|integral(?:\s+of)?)\s+(.+?)\s+from\s+(.+?)\s+to\s+(.+?)(?:\s+d([a-zA-Z]))?$",
        lowered,
        flags=re.I | re.S,
    )
    if m:
        expr = parse_math(prepare(m.group(1)))
        var = sp.Symbol(m.group(4)) if m.group(4) else default_variable(expr)
        return {
            "kind": "definite",
            "expr": expr,
            "var": var,
            "a": parse_bound(m.group(2)),
            "b": parse_bound(m.group(3)),
        }

    return None


def _split_args(inner: str) -> list[str]:
    """Split function arguments by top-level commas."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in inner:
        if ch in "([{":
            depth += 1
            current.append(ch)
        elif ch in ")]}":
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


def explain_calculus(question: str, task: dict, lang: str) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    kind = task["kind"]

    if kind == "diff":
        expr, var, order = task["expr"], task["var"], task.get("order", 1)
        steps.append(
            f"{t(lang, 'step')} 1: {t(lang, 'calc_identify_diff', var=var)}"
            + (f" (order {order})" if order > 1 else "")
        )
        steps.append(f"         f({var}) = {pretty(expr)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'calc_apply_diff')}")
        result = sp.diff(expr, var, order)
        steps.append(f"         {pretty(result)}")
        simplified = sp.simplify(result)
        if simplified != result:
            steps.append(f"{t(lang, 'step')} 3: {t(lang, 'calc_simplify')}")
            steps.append(f"         {pretty(simplified)}")
            result = simplified
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "integral":
        expr, var = task["expr"], task["var"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'calc_identify_int', var=var)}")
        steps.append(f"         ∫ {pretty(expr)} d{var}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'calc_apply_int')}")
        result = sp.integrate(expr, var)
        steps.append(f"         {pretty(result)}")
        simplified = sp.simplify(result)
        if simplified != result:
            steps.append(f"{t(lang, 'step')} 3: {t(lang, 'calc_simplify')}")
            steps.append(f"         {pretty(simplified)}")
            result = simplified
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)} {t(lang, 'calc_plus_c')}")
        return "\n".join(steps)

    if kind == "definite":
        expr, var, a, b = task["expr"], task["var"], task["a"], task["b"]
        steps.append(
            f"{t(lang, 'step')} 1: "
            + t(lang, "calc_identify_def", a=pretty(a), b=pretty(b), var=var)
        )
        steps.append(f"         ∫[{pretty(a)} → {pretty(b)}] {pretty(expr)} d{var}")
        anti = sp.integrate(expr, var)
        steps.append(
            f"{t(lang, 'step')} 2: "
            + t(lang, "calc_apply_def", a=pretty(a), b=pretty(b))
        )
        steps.append(f"         F({var}) = {pretty(anti)}")
        result = sp.integrate(expr, (var, a, b))
        steps.append(f"         F({pretty(b)}) - F({pretty(a)}) = {pretty(result)}")
        simplified = sp.simplify(result)
        if simplified != result:
            steps.append(f"{t(lang, 'step')} 3: {t(lang, 'calc_simplify')}")
            steps.append(f"         {pretty(simplified)}")
            result = simplified
        try:
            numeric = sp.N(result)
            if numeric != result:
                steps.append(f"         (decimal ~ {pretty(numeric)})")
        except Exception:
            pass
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "limit":
        expr, var, point = task["expr"], task["var"], task["point"]
        direction = task.get("dir", "+")
        steps.append(
            f"{t(lang, 'step')} 1: "
            + t(lang, "calc_identify_lim", var=var, point=pretty(point))
        )
        steps.append(f"         lim[{var}→{pretty(point)}] {pretty(expr)}")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'calc_apply_lim')}")
        result = sp.limit(expr, var, point, dir=direction)
        steps.append(f"         {pretty(result)}")
        simplified = sp.simplify(result)
        if simplified != result:
            steps.append(f"{t(lang, 'step')} 3: {t(lang, 'calc_simplify')}")
            steps.append(f"         {pretty(simplified)}")
            result = simplified
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    raise ValueError(f"Unknown calculus kind: {kind}")


def parse_math(text: str):
    return parse_expr(
        text,
        local_dict=SAFE_LOCALS,
        transformations=TRANSFORMATIONS,
        evaluate=False,
    )


def detect_symbols(expr) -> list:
    return sorted(expr.free_symbols, key=lambda s: s.name)


def format_solutions(solutions: list[dict]) -> list[str]:
    parts_list = []
    for sol in solutions:
        parts = []
        for var, value in sol.items():
            exact = pretty(sp.simplify(value))
            try:
                numeric = sp.N(value, 8)
                if value.is_rational is False and numeric != value:
                    parts.append(f"{var} = {exact} ~ {pretty(numeric)}")
                else:
                    parts.append(f"{var} = {exact}")
            except Exception:
                parts.append(f"{var} = {exact}")
        parts_list.append(", ".join(parts))
    return parts_list


def explain_equation(question: str, left_raw: str, right_raw: str, lang: str) -> str:
    left = parse_math(left_raw)
    right = parse_math(right_raw)
    equation = sp.Eq(left, right)
    diff = sp.together(left - right)
    numer, denom = diff.as_numer_denom()
    zero = sp.simplify(numer)
    symbols = detect_symbols(equation)

    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    step_n = 1

    if denom != 1 and symbols:
        steps.append(f"{t(lang, 'step')} {step_n}: {t(lang, 'clear_frac')}")
        steps.append(f"         denominator = {pretty(denom)}")
        steps.append(f"         {t(lang, 'becomes')}: {pretty(zero)} = 0")
        step_n += 1

    expanded = sp.expand(zero)
    if expanded != zero:
        steps.append(f"{t(lang, 'step')} {step_n}: {t(lang, 'expand_zero')}")
        steps.append(f"         {pretty(expanded)} = 0")
        step_n += 1
        zero = expanded
    elif step_n == 1:
        steps.append(f"{t(lang, 'step')} {step_n}: {t(lang, 'write_zero')}")
        steps.append(f"         {pretty(zero)} = 0")
        step_n += 1

    degree = None
    if len(symbols) == 1:
        try:
            degree = sp.degree(sp.Poly(sp.expand(zero), symbols[0]))
        except Exception:
            degree = None

    if degree == 2:
        var = symbols[0]
        poly = sp.Poly(sp.expand(zero), var)
        a, b, c = (pretty(coef) for coef in poly.all_coeffs())
        steps.append(
            f"{t(lang, 'step')} {step_n}: "
            + t(lang, "quadratic", var=var, a=a, b=b, c=c)
        )
        step_n += 1
        factored = sp.factor(zero)
        if factored != zero:
            steps.append(f"{t(lang, 'step')} {step_n}: {t(lang, 'factor')}")
            steps.append(f"         {pretty(factored)} = 0")
            step_n += 1

    if not symbols:
        truth = sp.simplify(equation) == True  # noqa: E712
        steps.append(f"{t(lang, 'step')} {step_n}: {t(lang, 'no_var_check')}")
        steps.append(
            f"{t(lang, 'answer')}: {t(lang, 'true') if truth else t(lang, 'false')}"
        )
        return "\n".join(steps)

    solutions = sp.solve(equation, *symbols, dict=True)

    if solutions:
        valid = []
        for sol in solutions:
            try:
                if denom.subs(sol) == 0:
                    continue
                check_left = sp.simplify(left.subs(sol))
                check_right = sp.simplify(right.subs(sol))
                if check_left.has(sp.zoo, sp.oo, -sp.oo) or check_right.has(
                    sp.zoo, sp.oo, -sp.oo
                ):
                    continue
                valid.append(sol)
            except Exception:
                valid.append(sol)
        solutions = valid

    if degree == 1 and len(symbols) == 1:
        steps.append(
            f"{t(lang, 'step')} {step_n}: "
            + t(lang, "solve_linear", var=symbols[0])
        )
    elif degree and degree > 2:
        steps.append(
            f"{t(lang, 'step')} {step_n}: "
            + t(lang, "solve_poly", degree=degree)
        )
    elif len(symbols) > 1:
        names = ", ".join(str(s) for s in symbols)
        steps.append(
            f"{t(lang, 'step')} {step_n}: " + t(lang, "solve_multi", names=names)
        )
    else:
        steps.append(f"{t(lang, 'step')} {step_n}: {t(lang, 'solve_eq')}")

    if not solutions:
        steps.append(t(lang, "no_valid"))
        steps.append(f"{t(lang, 'answer')}: {t(lang, 'no_solution')}")
        return "\n".join(steps)

    answer_parts = format_solutions(solutions)
    for i, part in enumerate(answer_parts, start=1):
        label = (
            f"{t(lang, 'solution')} {i}"
            if len(answer_parts) > 1
            else t(lang, "solution")
        )
        steps.append(f"         {label}: {part}")

    if len(symbols) == 1:
        var = symbols[0]
        val = solutions[0][var]
        try:
            check_left = sp.simplify(left.subs(var, val))
            check_right = sp.simplify(right.subs(var, val))
            steps.append(
                f"{t(lang, 'check')}: {t(lang, 'substitute')} {var} = "
                f"{pretty(sp.simplify(val))} -> "
                f"{pretty(check_left)} = {pretty(check_right)}"
            )
        except Exception:
            pass

    if len(answer_parts) == 1:
        steps.append(f"\n{t(lang, 'answer')}: {answer_parts[0]}")
    else:
        steps.append(f"\n{t(lang, 'answer')}: " + "  |  ".join(answer_parts))
    return "\n".join(steps)


def explain_system(question: str, equations_raw: list[str], lang: str) -> str:
    eqs = []
    for piece in equations_raw:
        if "=" not in piece:
            raise ValueError(t(lang, "need_eq"))
        left_raw, right_raw = piece.split("=", 1)
        eqs.append(sp.Eq(parse_math(left_raw), parse_math(right_raw)))

    symbols = sorted(
        {sym for eq in eqs for sym in eq.free_symbols},
        key=lambda s: s.name,
    )
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    steps.append(f"{t(lang, 'step')} 1: {t(lang, 'system_count', n=len(eqs))}")
    for i, eq in enumerate(eqs, start=1):
        steps.append(f"         ({i}) {pretty(eq.lhs)} = {pretty(eq.rhs)}")

    names = ", ".join(str(s) for s in symbols) or t(lang, "none_vars")
    steps.append(f"{t(lang, 'step')} 2: {t(lang, 'system_method')}")
    steps.append(f"         {t(lang, 'solve_vars', names=names)}")

    # Show a simple elimination hint for 2 linear equations in 2 variables
    if len(eqs) == 2 and len(symbols) == 2:
        x, y = symbols
        e1 = sp.Eq(sp.expand(eqs[0].lhs - eqs[0].rhs), 0)
        e2 = sp.Eq(sp.expand(eqs[1].lhs - eqs[1].rhs), 0)
        a1, b1 = e1.lhs.coeff(x), e1.lhs.coeff(y)
        a2, b2 = e2.lhs.coeff(x), e2.lhs.coeff(y)
        if a1 is not None and a2 is not None and a1 != 0 and a2 != 0:
            elim = sp.expand(a2 * e1.lhs - a1 * e2.lhs)
            steps.append(
                f"         elimination: ({pretty(a2)})·(1) - ({pretty(a1)})·(2)"
            )
            steps.append(f"         => {pretty(elim)} = 0")

    solutions = sp.solve(eqs, symbols, dict=True)

    if not solutions:
        # Distinguish inconsistent vs underdetermined when possible
        try:
            reduced = sp.linear_eq_to_matrix(
                [sp.Eq(eq.lhs - eq.rhs, 0) for eq in eqs], symbols
            )
            A, b = reduced
            rank_a = A.rank()
            rank_aug = A.row_join(b).rank()
            if rank_a < rank_aug:
                steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'no_solution')}")
            elif rank_a < len(symbols):
                steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'system_infinite')}")
            else:
                steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'no_solution')}")
        except Exception:
            steps.append(f"\n{t(lang, 'answer')}: {t(lang, 'no_solution')}")
        return "\n".join(steps)

    answer_parts = format_solutions(solutions)
    step_n = 3
    steps.append(f"{t(lang, 'step')} {step_n}: {t(lang, 'solution')}")
    for i, part in enumerate(answer_parts, start=1):
        label = (
            f"{t(lang, 'solution')} {i}"
            if len(answer_parts) > 1
            else t(lang, "solution")
        )
        steps.append(f"         {label}: {part}")

    # Verify first solution in all equations
    sol = solutions[0]
    steps.append(f"{t(lang, 'step')} {step_n + 1}: {t(lang, 'system_check')}")
    for i, eq in enumerate(eqs, start=1):
        try:
            left = sp.simplify(eq.lhs.subs(sol))
            right = sp.simplify(eq.rhs.subs(sol))
            steps.append(
                f"         ({i}) {pretty(left)} = {pretty(right)}"
            )
        except Exception:
            continue

    if len(answer_parts) == 1:
        steps.append(f"\n{t(lang, 'answer')}: {answer_parts[0]}")
    else:
        steps.append(f"\n{t(lang, 'answer')}: " + "  |  ".join(answer_parts))
    return "\n".join(steps)


def split_system(text: str) -> list[str] | None:
    """Split simultaneous equations from common user formats."""
    raw = text.strip()
    # Remove helpful prefixes
    raw = re.sub(
        r"^(?:solve|simultaneous|system|mfumo|联立方程|方程组)\s*(?:equations?)?\s*[:：-]?\s*",
        "",
        raw,
        flags=re.I,
    )
    prepared = prepare(raw)

    # Normalize separators: newlines, "and", "&", "|", ";"
    normalized = prepared
    normalized = re.sub(r"[\r\n]+", ";", normalized)
    normalized = re.sub(r"\s+(?:and|na|与|和)\s+", ";", normalized, flags=re.I)
    normalized = re.sub(r"\s*&\s*", ";", normalized)
    normalized = re.sub(r"\s*\|\s*", ";", normalized)

    if ";" in normalized:
        parts = [p.strip() for p in normalized.split(";") if p.strip()]
        if len(parts) >= 2 and all("=" in p for p in parts):
            return parts

    # Comma-separated equations: x+y=5, x-y=1
    if normalized.count("=") >= 2:
        parts = [p.strip() for p in re.split(r",(?![^()]*\))", normalized) if p.strip()]
        if len(parts) >= 2 and all("=" in p for p in parts):
            return parts

    return None


def parse_int(text: str) -> int:
    value = sp.Integer(parse_math(text))
    return int(value)


def parse_set_literal(text: str) -> set:
    inner = text.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1].strip()
    if not inner:
        return set()
    parts = [p.strip() for p in _split_args(inner)]
    return {parse_math(p) for p in parts}


def format_set(values) -> str:
    def sort_key(v):
        try:
            return (0, float(v))
        except Exception:
            return (1, str(v))

    items = sorted(values, key=sort_key)
    return "{" + ", ".join(pretty(v) for v in items) + "}"


def detect_discrete(raw: str) -> dict | None:
    """Parse common discrete-math request forms."""
    text = prepare(raw).strip()
    lowered = text.lower()

    # C(n,k) / comb(n,k) / binomial(n,k) / n choose k / nCk
    m = re.match(
        r"^(?:c|comb|binomial)\s*\(\s*(.+?)\s*,\s*(.+?)\s*\)$",
        text,
        flags=re.I,
    )
    if m:
        return {"kind": "comb", "n": parse_int(m.group(1)), "k": parse_int(m.group(2))}
    m = re.match(r"^(\d+)\s*[cC]\s*(\d+)$", text)
    if m:
        return {"kind": "comb", "n": int(m.group(1)), "k": int(m.group(2))}
    m = re.match(r"^(.+?)\s+choose\s+(.+)$", lowered)
    if m:
        return {"kind": "comb", "n": parse_int(m.group(1)), "k": parse_int(m.group(2))}

    # P(n,k) / perm(n,k) / nPk
    m = re.match(r"^(?:p|perm|permutation)\s*\(\s*(.+?)\s*,\s*(.+?)\s*\)$", text, flags=re.I)
    if m:
        return {"kind": "perm", "n": parse_int(m.group(1)), "k": parse_int(m.group(2))}
    m = re.match(r"^(\d+)\s*[pP]\s*(\d+)$", text)
    if m:
        return {"kind": "perm", "n": int(m.group(1)), "k": int(m.group(2))}

    # n! / factorial(n)
    m = re.match(r"^factorial\s*\(\s*(.+?)\s*\)$", text, flags=re.I)
    if m:
        return {"kind": "fact", "n": parse_int(m.group(1))}
    m = re.match(r"^(\d+)\s*!$", text)
    if m:
        return {"kind": "fact", "n": int(m.group(1))}

    # gcd / lcm
    m = re.match(r"^gcd\s*\(\s*(.+?)\s*,\s*(.+?)\s*\)$", text, flags=re.I)
    if m:
        return {"kind": "gcd", "a": parse_int(m.group(1)), "b": parse_int(m.group(2))}
    m = re.match(r"^lcm\s*\(\s*(.+?)\s*,\s*(.+?)\s*\)$", text, flags=re.I)
    if m:
        return {"kind": "lcm", "a": parse_int(m.group(1)), "b": parse_int(m.group(2))}

    # a mod b / mod(a,b)
    m = re.match(r"^mod\s*\(\s*(.+?)\s*,\s*(.+?)\s*\)$", text, flags=re.I)
    if m:
        return {"kind": "mod", "a": parse_int(m.group(1)), "b": parse_int(m.group(2))}
    m = re.match(r"^(.+?)\s+mod\s+(.+)$", lowered)
    if m:
        return {"kind": "mod", "a": parse_int(m.group(1)), "b": parse_int(m.group(2))}

    # pow(a,b,m) modular power
    m = re.match(
        r"^(?:pow|powmod|modpow)\s*\(\s*(.+?)\s*,\s*(.+?)\s*,\s*(.+?)\s*\)$",
        text,
        flags=re.I,
    )
    if m:
        return {
            "kind": "powmod",
            "a": parse_int(m.group(1)),
            "b": parse_int(m.group(2)),
            "m": parse_int(m.group(3)),
        }

    # is_prime(n)
    m = re.match(r"^(?:is_?prime|prime)\s*\(\s*(.+?)\s*\)$", text, flags=re.I)
    if m:
        return {"kind": "prime", "n": parse_int(m.group(1))}

    # fib(n) / fibonacci(n)
    m = re.match(r"^(?:fib|fibonacci)\s*\(\s*(.+?)\s*\)$", text, flags=re.I)
    if m:
        return {"kind": "fib", "n": parse_int(m.group(1))}

    # sum(i, (i,1,n)) / Sum(...)
    m = re.match(r"^(?:sum|summation)\s*\((.+)\)$", text, flags=re.I | re.S)
    if m:
        parts = [p.strip() for p in _split_args(m.group(1))]
        if len(parts) >= 2:
            expr = parse_math(parts[0])
            bounds = re.match(
                r"^\(\s*([a-zA-Z])\s*,\s*(.+?)\s*,\s*(.+?)\s*\)$",
                parts[1],
            )
            if bounds:
                return {
                    "kind": "sum",
                    "expr": expr,
                    "var": sp.Symbol(bounds.group(1)),
                    "a": parse_math(bounds.group(2)),
                    "b": parse_math(bounds.group(3)),
                }

    # sum i^2 from 1 to 10
    m = re.match(
        r"^sum\s+(.+?)\s+from\s+(.+?)\s+to\s+(.+)$",
        lowered,
        flags=re.I | re.S,
    )
    if m:
        expr = parse_math(prepare(m.group(1)))
        var = default_variable(expr)
        return {
            "kind": "sum",
            "expr": expr,
            "var": var,
            "a": parse_math(m.group(2)),
            "b": parse_math(m.group(3)),
        }

    # Set operations: {1,2} U {2,3}
    m = re.match(
        r"^(\{.*?\})\s*(∪|union|u|\||∩|intersect|intersection|&|-|\\\\|difference)\s*(\{.*?\})$",
        text,
        flags=re.I | re.S,
    )
    if m:
        left = parse_set_literal(m.group(1))
        right = parse_set_literal(m.group(3))
        op = m.group(2).lower()
        if op in {"∪", "union", "u", "|"}:
            kind = "union"
        elif op in {"∩", "intersect", "intersection", "&"}:
            kind = "intersect"
        else:
            kind = "difference"
        return {"kind": "set", "op": kind, "left": left, "right": right}

    return None


def explain_discrete(question: str, task: dict, lang: str) -> str:
    steps = [f"{t(lang, 'question')}: {question.strip()}"]
    kind = task["kind"]

    if kind == "comb":
        n, k = task["n"], task["k"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_comb')}")
        steps.append(f"         C({n}, {k}) = {n}! / ({k}! · ({n}-{k})!)")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        result = sp.binomial(n, k)
        steps.append(f"         {pretty(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "perm":
        n, k = task["n"], task["k"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_perm')}")
        steps.append(f"         P({n}, {k}) = {n}! / ({n}-{k})!")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        result = sp.factorial(n) // sp.factorial(n - k)
        steps.append(f"         {pretty(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "fact":
        n = task["n"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_fact')}")
        steps.append(f"         {n}!")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        result = sp.factorial(n)
        steps.append(f"         {pretty(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "gcd":
        a, b = task["a"], task["b"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_gcd')}")
        steps.append(f"         gcd({a}, {b})")
        result = sp.gcd(a, b)
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        steps.append(f"         {pretty(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "lcm":
        a, b = task["a"], task["b"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_lcm')}")
        steps.append(f"         lcm({a}, {b})")
        result = sp.lcm(a, b)
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        steps.append(f"         {pretty(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "mod":
        a, b = task["a"], task["b"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_mod')}")
        steps.append(f"         {a} mod {b}")
        result = sp.Mod(a, b)
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        steps.append(f"         {pretty(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "powmod":
        a, b, m = task["a"], task["b"], task["m"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_powmod')}")
        steps.append(f"         {a}^{b} mod {m}")
        result = pow(a, b, m)
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        steps.append(f"         {result}")
        steps.append(f"\n{t(lang, 'answer')}: {result}")
        return "\n".join(steps)

    if kind == "prime":
        n = task["n"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_prime')}")
        steps.append(f"         is_prime({n})")
        result = bool(sp.isprime(n))
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        label = t(lang, "disc_yes") if result else t(lang, "disc_no")
        steps.append(f"         {label}")
        steps.append(f"\n{t(lang, 'answer')}: {label}")
        return "\n".join(steps)

    if kind == "fib":
        n = task["n"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_fib')}")
        steps.append(f"         F({n})")
        result = sp.fibonacci(n)
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        steps.append(f"         {pretty(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "sum":
        expr, var, a, b = task["expr"], task["var"], task["a"], task["b"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_sum')}")
        steps.append(f"         Σ[{pretty(a)} → {pretty(b)}] {pretty(expr)}")
        result = sp.summation(expr, (var, a, b))
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        steps.append(f"         {pretty(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {pretty(result)}")
        return "\n".join(steps)

    if kind == "set":
        left, right, op = task["left"], task["right"], task["op"]
        steps.append(f"{t(lang, 'step')} 1: {t(lang, 'disc_set')}")
        steps.append(f"         A = {format_set(left)}")
        steps.append(f"         B = {format_set(right)}")
        if op == "union":
            result = left | right
            steps.append(f"         A ∪ B")
        elif op == "intersect":
            result = left & right
            steps.append(f"         A ∩ B")
        else:
            result = left - right
            steps.append(f"         A − B")
        steps.append(f"{t(lang, 'step')} 2: {t(lang, 'disc_compute')}")
        steps.append(f"         {format_set(result)}")
        steps.append(f"\n{t(lang, 'answer')}: {format_set(result)}")
        return "\n".join(steps)

    raise ValueError(f"Unknown discrete kind: {kind}")


def extract_math_problem(raw: str) -> str:
    """Pull the solvable math part out of instructional / worded text."""
    text = raw.strip()
    if not text:
        return text

    # Already a compact math request
    if "\n" not in text and len(text) < 120:
        return text

    lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]

    # Prefer explicit math lines (contain = or known math starters)
    math_starters = (
        "d/dx",
        "diff(",
        "integrate",
        "limit",
        "lim ",
        "det(",
        "inv(",
        "rank(",
        "eigen",
        "solve(",
        "gcd(",
        "lcm(",
        "fib(",
        "c(",
        "p(",
        "sum(",
        "dot(",
        "cross(",
    )
    math_lines = []
    for ln in lines:
        low = ln.lower()
        if "=" in ln:
            # strip leading labels like "1)" "Eq1:" 
            cleaned = re.sub(r"^(?:eq(?:uation)?\s*)?\d+[).:\-]\s*", "", ln, flags=re.I)
            cleaned = re.sub(
                r"^(?:find|solve|tatua|hesabu|أوجد|حل|احسب)\s*[:：]?\s*",
                "",
                cleaned,
                flags=re.I,
            )
            math_lines.append(cleaned.strip())
        elif any(low.startswith(s) for s in math_starters) or re.match(
            r"^\d+[cCpP]\d+$", ln
        ) or ln.endswith("!"):
            math_lines.append(ln)

    if len(math_lines) >= 2 and all("=" in m for m in math_lines):
        return "; ".join(math_lines)
    if len(math_lines) == 1:
        return math_lines[0]

    # Look after instruction keywords on same/next content
    m = re.search(
        r"(?:tatua|solve|find|hesabu|أوجد|حل|احسب|求|解)\s*[:：]?\s*(.+)$",
        text,
        flags=re.I | re.S,
    )
    if m:
        tail = m.group(1).strip()
        # If tail still has prose + equations, recurse once on tail lines
        if "=" in tail or any(s in tail.lower() for s in math_starters):
            nested = extract_math_problem(tail)
            if nested:
                return nested

    # Fallback: join equation-looking fragments with ;
    eqs = re.findall(
        r"(?:^|[\n;])\s*([^\n;]{0,80}?=[^\n;]{1,40})",
        text,
        flags=re.M,
    )
    eqs = [e.strip(" :.-") for e in eqs if e.strip()]
    if len(eqs) >= 2:
        return "; ".join(eqs)
    if len(eqs) == 1:
        return eqs[0]

    return text


def explain(question: str, lang: str = "sw") -> str:
    lang = normalize_lang(lang)
    raw = question.strip()
    if not raw:
        return t(lang, "empty")

    problem = extract_math_problem(raw)

    try:
        extra = detect_extra(raw)
        if not extra:
            extra = detect_extra(problem)
        if extra:
            return explain_extra(raw, extra, lang, t)

        calc = detect_calculus(problem)
        if not calc and problem != raw:
            calc = detect_calculus(raw)
        if calc:
            return explain_calculus(raw if raw == problem else problem, calc, lang)

        la = detect_linear_algebra(problem)
        if la:
            return explain_linear_algebra(
                raw if raw == problem else problem, la, lang, t
            )

        discrete = detect_discrete(problem)
        if discrete:
            return explain_discrete(raw if raw == problem else problem, discrete, lang)

        system = split_system(problem)
        if system:
            return explain_system(problem, system, lang)

        prepared = prepare(problem)
        if "=" in prepared:
            left_raw, right_raw = prepared.split("=", 1)
            if not left_raw.strip() or not right_raw.strip():
                return t(lang, "incomplete")
            return explain_equation(problem, left_raw, right_raw, lang)

        return explain_expression(problem, prepared, lang)
    except Exception as exc:
        return t(lang, "parse_error", exc=exc)


def parse_steps(answer_text: str) -> list[dict]:
    """Turn a solver answer string into structured UI steps."""
    lines = [ln.rstrip() for ln in answer_text.splitlines() if ln.strip()]
    steps: list[dict] = []
    i = 0
    step_no = 0
    while i < len(lines):
        line = lines[i].strip()
        is_final = bool(re.match(r"^(jibu|answer|الجواب)\s*[:：]", line, flags=re.I))
        is_step = bool(re.match(r"^(hatua|step|خطوة)\s*\d+", line, flags=re.I))
        is_check = bool(re.match(r"^(ukaguzi|check|التحقق)\s*[:：]", line, flags=re.I))

        math_lines: list[str] = []
        while i + 1 < len(lines) and re.match(r"^\s{2,}\S", lines[i + 1]):
            i += 1
            math_lines.append(lines[i].strip())
        math = "\n".join(math_lines)

        if is_step:
            step_no += 1
            steps.append(
                {
                    "kind": "numbered",
                    "index": str(step_no),
                    "title": line,
                    "math": math,
                }
            )
        elif is_final:
            steps.append({"kind": "final", "index": "✓", "title": line, "math": math})
        elif is_check:
            steps.append({"kind": "check", "index": "✓", "title": line, "math": math})
        else:
            steps.append({"kind": "plain", "index": None, "title": line, "math": math})
        i += 1
    return steps


def solve_question(question: str, lang: str = "sw") -> dict:
    lang = normalize_lang(lang)
    answer = explain(question, lang)
    return {
        "ok": bool(question.strip()),
        "lang": lang,
        "answer": answer,
        "steps": parse_steps(answer),
    }


if __name__ == "__main__":
    question = input("Tafadhali andika swali la hesabu / Enter a math problem: ")
    print("\n--- Kiswahili ---\n")
    print(explain(question, "sw"))
    print("\n--- English ---\n")
    print(explain(question, "en"))
