"""Answer extraction, normalization, equivalence grading, and candidate clustering."""

from __future__ import annotations

import ast
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

_BOXED_RE = re.compile(r"\\boxed\s*\{")
_BOXED_START_RE = re.compile(r"^\\boxed\s*\{")
OPTION_LETTERS = [chr(ord("A") + i) for i in range(26)]


def _unwrap_full_boxed(s: str) -> Optional[str]:
    """Unwrap \\boxed{...} ONLY when its matching closing brace ends the string."""
    m = _BOXED_START_RE.match(s)
    if not m:
        return None
    start = m.end()
    depth = 1
    i = start
    while i < len(s) and depth > 0:
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0 or i != len(s):
        return None
    return s[start : i - 1].strip() or None


def cand_label(idx: int, cand_text: str, task_type: str) -> str:
    """Canonical prediction label for a candidate (option letter for MC, text otherwise)."""
    if task_type == "mc":
        if 0 <= idx < len(OPTION_LETTERS):
            return OPTION_LETTERS[idx]
        return cand_text
    return cand_text


def cand_matches_gold(idx: int, cand_text: str, gold: str, task_type: str) -> bool:
    """Check whether candidate at index `idx` matches `gold` (letter-aware for MC)."""
    return answers_equivalent(cand_label(idx, cand_text, task_type), gold, task_type)


def extract_boxed(text: str, require_balanced: bool = False) -> Optional[str]:
    """Extract content of the LAST \\boxed{...} expression (brace-balanced)."""
    matches = list(_BOXED_RE.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None if require_balanced else (text[start:].strip() or None)
    return text[start : i - 1].strip() or None


def extract_mc_answer(text: str, num_options: int) -> Optional[str]:
    """Extract multiple-choice option letter A..Z."""
    valid = {chr(ord("A") + i) for i in range(num_options)}
    boxed = extract_boxed(text)
    if boxed:
        # Handle "\text{A}", "[A]", "(A)", "A. ..."
        cleaned = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", boxed).strip()
        m = re.match(r"^\s*[\[\(]?([A-Za-z])[\]\)\.\:]?\s*$", cleaned)
        if m and m.group(1).upper() in valid:
            return m.group(1).upper()
        m = re.search(r"\b([A-J])\b", cleaned.upper())
        if m and m.group(1) in valid:
            return m.group(1)

    # Fallback patterns near end of output
    tail = text[-400:]
    for pat in (
        r"(?:final answer|correct answer|best answer|answer)\s*(?:is|:)\s*[\[\(]?\s*([A-J])\s*[\]\)]?",
        r"option\s+([A-J])\b",
    ):
        found = re.findall(pat, tail, flags=re.IGNORECASE)
        if found:
            cand = found[-1].upper()
            if cand in valid:
                return cand
    return None


def _strip_latex_wrappers(s: str) -> str:
    s = s.strip()
    # Unwrap outer display/inline math delimiters and \boxed{...} repeatedly
    for _ in range(4):
        prev = s
        s = s.strip()
        if s.startswith("\\[") and s.endswith("\\]") and len(s) >= 4:
            s = s[2:-2].strip()
        elif s.startswith("\\(") and s.endswith("\\)") and len(s) >= 4:
            s = s[2:-2].strip()
        elif s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
            s = s[2:-2].strip()
        elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
            s = s[1:-1].strip()
        bx = _unwrap_full_boxed(s)
        if bx is not None:
            s = bx
        if s == prev:
            break
    s = s.replace("\\left", "").replace("\\right", "")
    # Strip LaTeX thousands-separator `{,}` strictly between digits (e.g. `4{,}012{,}013`) without touching tuples
    s = re.sub(r"(?<=\d)\{,\}(?=\d{3}(?!\d))", "", s)
    s = s.replace("\\,", "").replace("\\;", "").replace("\\!", "").replace("\\ ", "")
    s = s.replace("\\%", "%").replace("\\$", "")
    s = s.replace("−", "-")
    s = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac\b", r"\\frac", s)
    s = re.sub(r"\\tfrac\b", r"\\frac", s)
    s = re.sub(r"\\dbinom\b", r"\\binom", s)
    s = re.sub(r"\\tbinom\b", r"\\binom", s)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)(?!\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*(\d)(?!\d)", r"\\sqrt{\1}", s)
    s = s.replace(" ", "")
    # Remove trailing punctuation
    s = s.rstrip(".,;")
    # Remove leading/trailing outer parens only if they match and do not wrap a comma tuple
    if s.startswith("(") and s.endswith(")") and "," not in s:
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    ok = False
                    break
        if ok and depth == 0:
            s = s[1:-1]
    return s


def normalize_numeric(s: str) -> Optional[str]:
    """Normalize plain numeric answers (GSM8K-style)."""
    if s is None:
        return None
    t = _strip_latex_wrappers(s)
    t = t.replace(",", "").replace("$", "").replace("%", "")
    # Match integer, decimal, or simple fraction
    if re.fullmatch(r"-?\d+(?:\.\d+)?", t):
        try:
            val = float(t)
            if abs(val - round(val)) < 1e-9:
                return str(int(round(val)))
            return f"{val:.10g}"
        except ValueError:
            return t
    return None


def extract_gsm8k_answer(text: str) -> Optional[str]:
    boxed = extract_boxed(text)
    if boxed is not None:
        num = normalize_numeric(boxed)
        if num is not None:
            return num
        m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", boxed)
        if m:
            return normalize_numeric(m[-1])
        return _strip_latex_wrappers(boxed)
    # Fallback "#### <num>"
    m = re.findall(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return normalize_numeric(m[-1])
    # Last number in tail
    tail = text[-200:]
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tail)
    if m:
        return normalize_numeric(m[-1])
    return None


def extract_math_answer(text: str) -> Optional[str]:
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed.strip()
    m = re.findall(r"(?:final answer|the answer)\s*(?:is|:)\s*([^\n\.]+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip()
    return None


def _split_top_level_tuple(s: str) -> Optional[List[str]]:
    t = s.strip()
    if not (t.startswith("(") and t.endswith(")")):
        return None
    inner = t[1:-1]
    parts: List[str] = []
    depth = 0
    buf: List[str] = []
    for ch in inner:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                return None
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if depth != 0:
        return None
    parts.append("".join(buf).strip())
    return parts if len(parts) >= 2 and all(parts) else None


_ALLOWED_SYMPY_FUNCS = frozenset({
    "sqrt", "binomial", "factorial", "sin", "cos", "tan", "log", "ln", "exp",
})
_SYMPY_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[A-Za-z]+|\*\*|[\+\-\*/\(\),]")
_MAX_SYMPY_AST_NODES = 120
_MAX_SYMPY_INT = 10 ** 100
_MAX_SYMPY_EXP = 2500
_MAX_SYMPY_SYM_EXP = 30
_MAX_SYMPY_FACTORIAL = 200
_MAX_SYMPY_BINOM_INT = 2000
_MAX_SYMPY_BINOM_SYM_K = 12


def _insert_implicit_mul(expr: str) -> Optional[str]:
    """Tokenize math string strictly and insert `*` for implicit multiplication."""
    tokens: List[str] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _SYMPY_TOKEN_RE.match(expr, pos)
        if not m:
            return None
        tokens.append(m.group(0))
        pos = m.end()
    if not tokens:
        return None

    def _is_val_end(tok: str) -> bool:
        return tok == ")" or tok[0].isdigit() or tok.isalpha()

    def _is_val_start(tok: str) -> bool:
        return tok == "(" or tok[0].isdigit() or tok.isalpha()

    out: List[str] = []
    for i, tok in enumerate(tokens):
        if i > 0:
            prev = tokens[i - 1]
            # Preserve function calls like sqrt(...) or binomial(...)
            is_func_call = prev in _ALLOWED_SYMPY_FUNCS and tok == "("
            if not is_func_call and _is_val_end(prev) and _is_val_start(tok):
                out.append("*")
        out.append(tok)
    return " ".join(out)


def _try_sympy_equiv(a: str, b: str) -> bool:
    try:
        import sympy as sp
    except Exception:
        return False

    func_map = {
        "sqrt": (sp.sqrt, 1),
        "binomial": (sp.binomial, 2),
        "factorial": (sp.factorial, 1),
        "sin": (sp.sin, 1),
        "cos": (sp.cos, 1),
        "tan": (sp.tan, 1),
        "log": (sp.log, 1),
        "ln": (sp.log, 1),
        "exp": (sp.exp, 1),
    }

    def _replace_brace_cmd(text: str, cmd: str, n_args: int, fmt_fn) -> Tuple[str, bool]:
        """Iteratively replace balanced LaTeX commands like \\frac{a}{b} or \\binom{a}{b}."""
        token = f"\\{cmd}"
        for _ in range(12):
            idx = text.find(token)
            if idx < 0:
                break
            pos = idx + len(token)
            args: List[str] = []
            ok = True
            for _a in range(n_args):
                while pos < len(text) and text[pos].isspace():
                    pos += 1
                if pos >= len(text):
                    ok = False
                    break
                if text[pos] == "{":
                    depth = 1
                    j = pos + 1
                    while j < len(text) and depth > 0:
                        if text[j] == "{":
                            depth += 1
                        elif text[j] == "}":
                            depth -= 1
                        j += 1
                    if depth != 0:
                        ok = False
                        break
                    args.append(text[pos + 1 : j - 1])
                    pos = j
                else:
                    # Reject ambiguous unbraced multi-digit args like \sqrt16
                    if text[pos].isdigit() and pos + 1 < len(text) and text[pos + 1].isdigit():
                        return text, False
                    args.append(text[pos])
                    pos += 1
            if not ok or len(args) != n_args:
                return text, False
            text = text[:idx] + fmt_fn(*args) + text[pos:]
        return text, True

    def _eval_ast(node: ast.AST):
        if isinstance(node, ast.Expression):
            return _eval_ast(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("bool not allowed")
            if isinstance(node.value, int):
                if abs(node.value) > _MAX_SYMPY_INT:
                    raise ValueError("int too large")
                return sp.Integer(node.value)
            if isinstance(node.value, float):
                return sp.Rational(str(node.value))
            raise ValueError("unsupported constant")
        if isinstance(node, ast.Name):
            name = node.id
            if name == "pi":
                return sp.pi
            # Intentionally do NOT map "e" -> sp.E (keeps coefficient `e` symbolic)
            if len(name) == 1 and name.isascii() and name.isalpha():
                return sp.Symbol(name)
            raise ValueError(f"disallowed identifier: {name}")
        if isinstance(node, ast.UnaryOp):
            operand = _eval_ast(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError("disallowed unary op")
        if isinstance(node, ast.BinOp):
            left = _eval_ast(node.left)
            if isinstance(node.op, ast.Pow):
                exp_has_pow = any(isinstance(sub, ast.Pow) for sub in ast.walk(node.right))
                right = _eval_ast(node.right)
                if getattr(right, "is_number", False) and not right.free_symbols:
                    try:
                        r_abs = abs(float(right.evalf()))
                    except Exception as exc:
                        raise ValueError("unbounded exponent") from exc
                    if r_abs > _MAX_SYMPY_EXP:
                        raise ValueError("exponent too large")
                    if left.free_symbols:
                        if not getattr(right, "is_integer", False):
                            return left ** right
                        r_int = int(right)
                        if r_int < 0 or r_int > _MAX_SYMPY_SYM_EXP:
                            raise ValueError("symbolic exponent out of range")
                    return left ** right
                if exp_has_pow:
                    raise ValueError("nested power tower disallowed")
                return left ** right
            right = _eval_ast(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            raise ValueError("disallowed binop")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("disallowed call")
            fname = node.func.id
            if fname not in func_map:
                raise ValueError(f"disallowed func: {fname}")
            fn, arity = func_map[fname]
            if len(node.args) != arity:
                raise ValueError("wrong arity")
            eval_args = [_eval_ast(arg) for arg in node.args]
            if fname == "factorial":
                arg0 = eval_args[0]
                if not getattr(arg0, "is_integer", False) or arg0.free_symbols:
                    raise ValueError("factorial requires concrete int")
                n_val = int(arg0)
                if n_val < 0 or n_val > _MAX_SYMPY_FACTORIAL:
                    raise ValueError("factorial out of bounds")
                return sp.factorial(n_val)
            if fname == "binomial":
                n_arg, k_arg = eval_args
                if n_arg.free_symbols or k_arg.free_symbols:
                    if k_arg.free_symbols or not getattr(k_arg, "is_integer", False):
                        raise ValueError("symbolic binomial requires concrete int k")
                    k_val = int(k_arg)
                    if k_val < 0 or k_val > _MAX_SYMPY_BINOM_SYM_K:
                        raise ValueError("symbolic binomial k out of bounds")
                    return sp.binomial(n_arg, k_val)
                if getattr(n_arg, "is_integer", False) and getattr(k_arg, "is_integer", False):
                    if abs(int(n_arg)) > _MAX_SYMPY_BINOM_INT or abs(int(k_arg)) > _MAX_SYMPY_BINOM_INT:
                        raise ValueError("binomial int out of bounds")
                return sp.binomial(n_arg, k_arg)
            return fn(*eval_args)
        raise ValueError(f"disallowed AST node: {type(node).__name__}")

    def _safe_latex_fallback_allowed(s_clean: str) -> bool:
        if "\\" not in s_clean or len(s_clean) > 100:
            return False
        if re.search(r"\d{4,}!", s_clean):
            return False
        if re.search(r"\\sqrt\s*\d\d", s_clean):
            return False
        # Reject prose words outside LaTeX command names
        stripped_cmds = re.sub(r"\\[a-zA-Z]+", " ", s_clean)
        if re.search(r"[a-zA-Z]{3,}", stripped_cmds):
            return False
        # Reject obvious nested power towers with large numbers
        if s_clean.count("^") >= 2 and re.search(r"\b(?:[2-9]\d|\d{3,})\b", s_clean):
            return False
        return True

    def _to_expr(s: str):
        s_clean = s.strip()
        if not s_clean or len(s_clean) > 160:
            return None
        s_py = (
            s_clean.replace("\\dfrac", "\\frac")
            .replace("\\tfrac", "\\frac")
            .replace("\\dbinom", "\\binom")
            .replace("\\tbinom", "\\binom")
            .replace("\\pi", "pi")
            .replace("\\cdot", "*")
            .replace("\\times", "*")
            .replace("\\left", "")
            .replace("\\right", "")
        )
        s_py, ok_b = _replace_brace_cmd(s_py, "binom", 2, lambda x, y: f"binomial(({x}),({y}))")
        if not ok_b:
            return None
        s_py, ok_f = _replace_brace_cmd(s_py, "frac", 2, lambda x, y: f"(({x})/({y}))")
        if not ok_f:
            return None
        s_py, ok_s = _replace_brace_cmd(s_py, "sqrt", 1, lambda x: f"sqrt(({x}))")
        if not ok_s:
            return None
        # Convert braced exponents ^{...} -> **(...) and remaining {..} -> (..)
        s_py = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", s_py)
        s_py = s_py.replace("^", "**").replace("{", "(").replace("}", ")")
        # Handle simple integer factorials like 5! -> factorial(5)
        s_py = re.sub(r"(\d+)!", r"factorial(\1)", s_py)
        if "\\" not in s_py and re.fullmatch(r"[0-9a-zA-Z\+\-\*/\(\)\.\s,]+", s_py):
            expr_str = _insert_implicit_mul(s_py)
            if expr_str is None:
                return None
            try:
                tree = ast.parse(expr_str, mode="eval")
                if sum(1 for _ in ast.walk(tree)) > _MAX_SYMPY_AST_NODES:
                    return None
                return _eval_ast(tree)
            except Exception:
                return None
        if not _safe_latex_fallback_allowed(s_clean):
            return None
        try:
            from sympy.parsing.latex import parse_latex
            return parse_latex(s_clean)
        except Exception:
            return None

    ea = _to_expr(a)
    eb = _to_expr(b)
    if ea is None or eb is None:
        return False
    if not isinstance(ea, sp.Basic) or not isinstance(eb, sp.Basic):
        return False
    bad_atoms = (sp.zoo, sp.nan, sp.oo, -sp.oo)
    if ea.has(*bad_atoms) or eb.has(*bad_atoms):
        return False
    try:
        if ea == eb:
            return True
        diff = ea - eb
        if diff.has(*bad_atoms):
            return False
        if sp.count_ops(diff) <= 80:
            if sp.expand(diff) == 0:
                return True
            if sp.simplify(diff) == 0:
                return True
        # Exact rational/integer expressions MUST NOT use floating-point relative tolerance
        # (prevents false positives like `9*2^2011` vs `36*2^2009 + 36` where 2^-2009 << 1e-30).
        if getattr(ea, "is_rational", False) and getattr(eb, "is_rational", False):
            return bool(sp.cancel(diff) == 0)
        if getattr(ea, "is_number", False) and getattr(eb, "is_number", False) and not ea.free_symbols and not eb.free_symbols:
            vd = diff.evalf(80)
            if vd.has(*bad_atoms):
                return False
            return bool(abs(vd) <= sp.Float("1e-30"))
    except Exception:
        return False
    return False


def answers_equivalent(a: Optional[str], b: Optional[str], task_type: str = "math") -> bool:
    """Check whether two extracted answers are equivalent."""
    if a is None or b is None:
        return False
    if task_type == "mc":
        sa_mc, sb_mc = str(a).strip().upper(), str(b).strip().upper()
        return bool(sa_mc) and sa_mc == sb_mc
    if task_type == "gsm8k":
        na = normalize_numeric(a)
        nb = normalize_numeric(b)
        if na is not None and nb is not None:
            return na == nb
        return _strip_latex_wrappers(a).lower() == _strip_latex_wrappers(b).lower()

    # Math equivalence
    sa = _strip_latex_wrappers(a)
    sb = _strip_latex_wrappers(b)
    if not sa or not sb:
        return False
    if sa == sb or sa.lower() == sb.lower():
        return True
    na = normalize_numeric(a)
    nb = normalize_numeric(b)
    if na is not None and nb is not None and na == nb:
        return True
    ta = _split_top_level_tuple(sa)
    tb = _split_top_level_tuple(sb)
    if ta is not None and tb is not None and len(ta) == len(tb):
        return all(answers_equivalent(xa, xb, "math") for xa, xb in zip(ta, tb))
    return _try_sympy_equiv(sa, sb)


def extract_answer(text: str, task_type: str, num_options: int = 0) -> Optional[str]:
    if task_type == "mc":
        return extract_mc_answer(text, num_options)
    if task_type == "gsm8k":
        return extract_gsm8k_answer(text)
    return extract_math_answer(text)


def cluster_open_candidates(
    raw_answers: Sequence[Optional[str]],
    task_type: str,
    max_candidates: int = 8,
) -> Tuple[List[str], List[int]]:
    """Cluster open-ended candidate answers by equivalence; keep top `max_candidates`.

    Returns:
        reps: Representative string for each cluster (ordered by descending count).
        counts: Sample count for each cluster.
    """
    clusters: List[Tuple[str, int]] = []
    for ans in raw_answers:
        if ans is None:
            continue
        cleaned = ans.strip()
        if not cleaned or len(cleaned) > 120:
            continue
        matched = False
        for i, (rep, cnt) in enumerate(clusters):
            if answers_equivalent(cleaned, rep, task_type=task_type):
                clusters[i] = (rep, cnt + 1)
                matched = True
                break
        if not matched:
            clusters.append((cleaned, 1))
    clusters.sort(key=lambda x: (-x[1], len(x[0])))
    top = clusters[:max_candidates]
    return [r for r, _ in top], [c for _, c in top]
