"""Run 5A core utilities: 32K thinking Pareto replay & gated Diff-GenRM.

Addresses every flaw audited across Runs 3 & 4:
  - Chat-template-safe `<think>` splitting (`prompt_opened_think=True/False`).
  - No regex scraping of unfinished `<think>` monologues; clean `var = val` LHS stripping.
  - Single shared cluster ranking & tie-breaker across MV and GenRM (zero ghost flips).
  - Head+tail trace excerpts preserving early problem setup and final conclusion.
  - Nested `{4K, 6K, 8K, 16K, 32K}` Pareto replay with unbiased `avg@k`, zero-param
    `Adapt-C3` + lossless majority-lock cancellation, and empirical `r(split)` priors.
  - Exact close-split `(p_j, rho, b, m)` diagnostics and 5-fold OOF Bayes log-odds fusion.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from grader import _unwrap_full_boxed, answers_equivalent, extract_boxed, extract_mc_answer
except ImportError:  # pragma: no cover
    from src.grader import _unwrap_full_boxed, answers_equivalent, extract_boxed, extract_mc_answer


DEFAULT_CAPS: Tuple[int, ...] = (4096, 6144, 8192, 16384, 32768)
ALPHA_GRID: Tuple[float, ...] = (0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0)

_LHS_ASSIGN_RE = re.compile(r"^\s*(?:[A-Za-z_][A-Za-z0-9_\\\{\}]{0,12}|\([A-Za-z0-9_,\s]{1,24}\))\s*=\s*([^=]+)$")


def split_think_and_answer(text: str, prompt_opened_think: bool = False) -> Tuple[str, str, bool]:
    """Split `<think>...</think>` trace from final answer body safely.

    Returns ``(think_text, answer_body, has_close_think)``. When the prompt itself
    already opened ``<think>`` (``prompt_opened_think=True``), missing ``</think>``
    ALWAYS means truncated reasoning and returns an empty ``answer_body``.
    """
    if not text:
        return "", "", False
    if "</think>" in text:
        think, ans = text.rsplit("</think>", 1)
        return think.replace("<think>", "").strip(), ans.strip(), True
    if "<think>" in text or prompt_opened_think:
        return text.replace("<think>", "").strip(), "", False
    return "", text.strip(), False


def strip_lhs_assignment(s: str) -> str:
    """Unwrap outer math/boxed delimiters and strip simple assignments like ``xy = 25`` or ``(x,y,z) = (2,4,6)``."""
    cleaned = s.strip()
    for _ in range(4):
        prev = cleaned
        if cleaned.startswith("\\[") and cleaned.endswith("\\]") and len(cleaned) >= 4:
            cleaned = cleaned[2:-2].strip()
        elif cleaned.startswith("\\(") and cleaned.endswith("\\)") and len(cleaned) >= 4:
            cleaned = cleaned[2:-2].strip()
        elif cleaned.startswith("$$") and cleaned.endswith("$$") and len(cleaned) >= 4:
            cleaned = cleaned[2:-2].strip()
        elif cleaned.startswith("$") and cleaned.endswith("$") and len(cleaned) >= 2:
            cleaned = cleaned[1:-1].strip()
        bx = _unwrap_full_boxed(cleaned)
        if bx is not None:
            cleaned = bx
        if cleaned == prev:
            break
    if not cleaned:
        return cleaned
    m = _LHS_ASSIGN_RE.match(cleaned)
    if m:
        rhs = m.group(1).strip()
        if rhs and len(rhs) < len(cleaned):
            return rhs
    return cleaned


def _has_top_level_add_sub(expr: str) -> bool:
    depth = 0
    for i, ch in enumerate(expr):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and ch in "+-" and i > 0:
            return True
    return False


def _extract_single_rhs(s: str) -> Optional[str]:
    """Return RHS only for safe single-assignment equations (never `1=0`, `2+2=5`, `3x=12`, `x^2-1=0`)."""
    t = s.strip()
    if not t or "=" not in t:
        return None
    if re.search(r"(==|<=|>=|!=|:=|=:|\\leq|\\geq|\\neq|\\equiv|\\le(?![a-zA-Z])|\\ge(?![a-zA-Z]))", t):
        return None
    if t.count("=") != 1:
        return None
    lhs, rhs = t.split("=", 1)
    lhs, rhs = lhs.strip(), rhs.strip()
    if not lhs or not rhs:
        return None
    # Purely numeric LHS (e.g. `8282 = 91^2+1` vs `1 = 0`): require LHS == RHS mathematically
    if not re.search(r"[A-Za-z]", lhs):
        return rhs if answers_equivalent(lhs, rhs, "math") else None
    # Reject equation-like LHS forms (`3x = 12`, `x^2 = 4`, `x^2 - 1 = 0`, `x + 1 = 0`)
    if re.match(r"^\s*-?\d+(?:\.\d+)?\s*[A-Za-z]", lhs):
        return None
    if re.match(r"^\s*[A-Za-z]\s*(?:\^|\*\*)", lhs):
        return None
    if _has_top_level_add_sub(lhs):
        return None
    return rhs


def answers_equivalent_v5(a: Optional[str], b: Optional[str], task_type: str = "math") -> bool:
    """Parity wrapper around grader equivalence with MC `str()` safety & LHS stripping."""
    if a is None or b is None:
        return False
    if task_type == "mc":
        sa_mc, sb_mc = str(a).strip().upper(), str(b).strip().upper()
        return bool(sa_mc) and sa_mc == sb_mc
    sa = strip_lhs_assignment(str(a))
    sb = strip_lhs_assignment(str(b))
    if not sa or not sb:
        return False
    if answers_equivalent(sa, sb, task_type):
        return True
    # Only strip a single bare `=` when EXACTLY ONE side contains `=` (preserves equation distinctness)
    if task_type == "math":
        a_has_eq = "=" in sa
        b_has_eq = "=" in sb
        if a_has_eq != b_has_eq:
            rhs = _extract_single_rhs(sa if a_has_eq else sb)
            other = sb if a_has_eq else sa
            if rhs is not None:
                return answers_equivalent(rhs, other, "math")
    return False


def extract_forced_math_answer(text: str) -> Optional[str]:
    """Extract a braced-LaTeX math answer from a forced ``\\boxed{`` completion safely."""
    if not text:
        return None
    bx = extract_boxed("\\boxed{" + text, require_balanced=True)
    if bx is not None:
        return strip_lhs_assignment(bx.strip()) or None
    if "{" not in text and "}" not in text:
        return strip_lhs_assignment(text.strip()) or None
    return None


def extract_clean_answer(
    text: str,
    task_type: str,
    num_options: int = 0,
    prompt_opened_think: bool = False,
) -> Optional[str]:
    """Extract final answer strictly from post-`</think>` body (never raw unfinished CoT)."""
    _, body, _ = split_think_and_answer(text, prompt_opened_think=prompt_opened_think)
    if not body:
        return None
    if task_type == "mc":
        return extract_mc_answer(body, num_options)
    bx = extract_boxed(body, require_balanced=True)
    if bx is not None:
        return strip_lhs_assignment(bx.strip()) or None
    return None


def detect_repetition_loop(text: str, ngram: int = 12, min_repeats: int = 4) -> bool:
    """Return True if any word ``ngram`` repeats at least ``min_repeats`` times."""
    if not text:
        return False
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < ngram * min_repeats:
        return False
    counts = Counter(tuple(words[i : i + ngram]) for i in range(len(words) - ngram + 1))
    return bool(counts and counts.most_common(1)[0][1] >= min_repeats)


def _path_lp_score(path: Dict[str, Any]) -> float:
    feats = path.get("lp_feats")
    if isinstance(feats, Sequence) and len(feats) >= 3:
        return float(feats[0]) + 0.5 * float(feats[2])
    if path.get("lp_score") is not None:
        return float(path["lp_score"])
    return -999.0


def build_head_tail_excerpt(
    raw_text: str,
    max_chars: int = 6000,
    prompt_opened_think: bool = False,
) -> str:
    """Preserve early problem setup (head), final conclusion (tail), and full answer body."""
    think_t, ans_t, _ = split_think_and_answer(raw_text, prompt_opened_think=prompt_opened_think)
    ans_clean = ans_t.strip()
    if not think_t:
        return ans_clean[:max_chars]
    if len(ans_clean) > max_chars // 2:
        ans_clean = ans_clean[: max_chars // 2] + "\n...[truncated]..."
    budget = max_chars - len(ans_clean) - 64
    if budget <= 100:
        return ans_clean[:max_chars]
    if len(think_t) <= budget:
        think_part = think_t
    else:
        head_n = int(budget * 0.40)
        tail_n = max(0, budget - head_n - 24)
        think_part = think_t[:head_n].rstrip() + "\n\n...[middle omitted]...\n\n" + think_t[-tail_n:].lstrip()
    if ans_clean:
        return f"[Reasoning]\n{think_part}\n\n[Final Response]\n{ans_clean}"[:max_chars]
    return think_part[:max_chars]


@dataclass(frozen=True)
class AnswerCluster:
    """Clustered candidate answer with unified ranking metadata."""

    answer: str
    votes: int
    rep_index: int
    rep_score: float
    non_truncated: int
    excerpt_head_tail: str


def rank_answer_clusters(
    paths: Sequence[Dict[str, Any]],
    task_type: str,
    max_chars: int = 6000,
    prompt_opened_think: bool = False,
    answer_key: Optional[str] = None,
) -> List[AnswerCluster]:
    """Unified clusterer & single tie-breaker shared by MV and GenRM.

    Sort key: ``(-votes, -best_non_truncated, -best_lp_score, first_seen_idx)``.
    """
    clusters: List[Dict[str, Any]] = []
    for idx, p in enumerate(paths):
        ans = p.get(answer_key) if answer_key is not None else p.get("answer")
        if ans is None or not str(ans).strip():
            continue
        ans_s = str(ans).strip()
        non_trunc = 0 if (p.get("finish_reason") == "length" or bool(p.get("truncated", False))) else 1
        lp_score = _path_lp_score(p)
        rep_key = (non_trunc, lp_score, -idx)
        matched = None
        for cl in clusters:
            if answers_equivalent_v5(ans_s, cl["answer"], task_type):
                matched = cl
                break
        if matched is None:
            clusters.append({
                "answer": ans_s,
                "votes": 1,
                "first_idx": idx,
                "best_idx": idx,
                "best_key": rep_key,
                "best_non_trunc": non_trunc,
                "best_score": lp_score,
                "best_text": str(p.get("raw_text") or p.get("text") or ans_s),
            })
        else:
            matched["votes"] += 1
            if rep_key > matched["best_key"]:
                matched["best_idx"] = idx
                matched["best_key"] = rep_key
                matched["best_non_trunc"] = non_trunc
                matched["best_score"] = lp_score
                matched["best_text"] = str(p.get("raw_text") or p.get("text") or ans_s)

    clusters.sort(key=lambda c: (-c["votes"], -c["best_non_trunc"], -c["best_score"], c["first_idx"]))
    return [
        AnswerCluster(
            answer=cl["answer"],
            votes=cl["votes"],
            rep_index=cl["best_idx"],
            rep_score=cl["best_score"],
            non_truncated=cl["best_non_trunc"],
            excerpt_head_tail=build_head_tail_excerpt(
                cl["best_text"], max_chars=max_chars, prompt_opened_think=prompt_opened_think
            ),
        )
        for cl in clusters
    ]


def is_close_split(clusters: Sequence[AnswerCluster], max_margin: int = 2) -> bool:
    """Return True iff top-2 competing clusters are within ``max_margin`` votes (e.g., 4-4, 5-3, 3-3-2)."""
    return len(clusters) >= 2 and (clusters[0].votes - clusters[1].votes) <= max_margin


def split_bucket_key(clusters: Sequence[AnswerCluster]) -> str:
    """Canonical vote-split label (e.g. ``8-0``, ``5-3``, ``4-4``, ``3-3-2``)."""
    if not clusters:
        return "0"
    if len(clusters) == 1:
        return f"{clusters[0].votes}-0"
    if len(clusters) == 2:
        return f"{clusters[0].votes}-{clusters[1].votes}"
    return f"{clusters[0].votes}-{clusters[1].votes}-multi"


def _path_at_cap(p: Dict[str, Any], cap: int) -> Dict[str, Any]:
    raw_tok = int(p.get("raw_tokens", p.get("n_tokens", 0)))
    if raw_tok <= cap:
        return {
            "answer": p.get("answer"),
            "correct": int(bool(p.get("correct", False))),
            "n_tokens": int(p.get("n_tokens", raw_tok)),
            "finish_reason": p.get("finish_reason", "stop"),
            "truncated": (p.get("finish_reason") == "length") or bool(p.get("truncated", False)),
            "is_loop": bool(p.get("is_loop", False)),
            "lp_score": _path_lp_score(p),
            "raw_text": str(p.get("raw_text") or ""),
        }
    cap_map = p.get("cap_answers") or {}
    cap_entry = cap_map.get(str(cap))
    if isinstance(cap_entry, dict):
        c_ans = cap_entry.get("answer")
        c_cor = int(bool(cap_entry.get("correct", False)))
        c_ft = int(cap_entry.get("forced_tokens", 0))
        c_loop = bool(cap_entry.get("is_loop", False))
    else:
        c_ans = cap_entry
        c_cor = 0
        c_ft = 0
        c_loop = False
    return {
        "answer": c_ans,
        "correct": c_cor,
        "n_tokens": cap + c_ft,
        "finish_reason": "length",
        "truncated": True,
        "is_loop": c_loop,
        "lp_score": _path_lp_score(p),
        "raw_text": str(p.get("raw_text") or ""),
    }


def simulate_budget_pareto(
    items: Sequence[Dict[str, Any]],
    caps: Sequence[int] = DEFAULT_CAPS,
    k_consensus: int = 3,
    adapt_c3_mode: str = "run5a_unanimous",
) -> Dict[str, Any]:
    """Compute nested thinking-budget Pareto frontier across ``caps``.

    ``adapt_c3_mode``:
      - ``"run5a_unanimous"`` (historical Run 5A DEV archive): stops on unanimous prefix
        ``m in (k_consensus, k_consensus+1)`` or ``c1 > k/2``.
      - ``"canonical_margin2"`` (canonical Paper 1 / Run 5B rule): stops whenever
        ``(c1 >= k_consensus and c1 - c2 >= 2) or (c1 - c2 > k - m)``.
    """
    out: Dict[str, Any] = {}
    n = len(items)
    if n == 0:
        return out

    for cap in caps:
        all_path_cor: List[int] = []
        all_path_tok: List[int] = []
        trunc_cnt = 0
        loop_cnt = 0
        oracle_hits = 0
        c3_accs: List[int] = []
        c3_toks: List[int] = []
        c3_stops: List[int] = []
        max_k = max((len(it.get("paths", [])) for it in items), default=1)
        mv_accs: Dict[int, List[int]] = {m: [] for m in range(1, max_k + 1)}
        mv_toks: Dict[int, List[int]] = {m: [] for m in range(1, max_k + 1)}
        split_hits: Dict[str, List[int]] = {}

        for it in items:
            tt = it["task_type"]
            gold = it["gold"]
            raw_paths = it.get("paths", [])
            cap_paths = [_path_at_cap(p, cap) for p in raw_paths]
            k_item = len(cap_paths)

            for p in cap_paths:
                cor = int(answers_equivalent_v5(p["answer"], gold, tt)) if p["answer"] is not None else 0
                p["correct"] = cor
                all_path_cor.append(cor)
                all_path_tok.append(int(p["n_tokens"]))
                if p["truncated"]:
                    trunc_cnt += 1
                if p.get("is_loop", False):
                    loop_cnt += 1

            if any(p["correct"] for p in cap_paths):
                oracle_hits += 1

            # MV@1..k curve using unified rank_answer_clusters
            for m in range(1, max_k + 1):
                pref = cap_paths[:m]
                cls_m = rank_answer_clusters(pref, tt, max_chars=256)
                pred_m = cls_m[0].answer if cls_m else None
                mv_accs[m].append(int(answers_equivalent_v5(pred_m, gold, tt)) if pred_m is not None else 0)
                mv_toks[m].append(sum(p["n_tokens"] for p in pref))

            # Full-k split prior r(split)
            cls_full = rank_answer_clusters(cap_paths, tt, max_chars=256)
            sk = split_bucket_key(cls_full)
            full_pred = cls_full[0].answer if cls_full else None
            split_hits.setdefault(sk, []).append(
                int(answers_equivalent_v5(full_pred, gold, tt)) if full_pred is not None else 0
            )

            # Adapt-C3 + Lossless Majority-Lock Cancellation
            used = cap_paths
            for m in range(1, k_item + 1):
                pref = cap_paths[:m]
                cls_p = rank_answer_clusters(pref, tt, max_chars=256)
                if not cls_p:
                    continue
                top_v = cls_p[0].votes
                sec_v = cls_p[1].votes if len(cls_p) > 1 else 0
                if adapt_c3_mode == "canonical_margin2":
                    if (top_v >= k_consensus and top_v - sec_v >= 2) or (top_v - sec_v > (k_item - m)):
                        used = pref
                        break
                else:
                    # 1) Historical Run 5A unanimous consensus stop at k_consensus or k_consensus+1
                    if m in (k_consensus, k_consensus + 1) and top_v == m:
                        used = pref
                        break
                    # 2) Lossless majority-lock: top answer strictly exceeds (k_item / 2)
                    if top_v > (k_item / 2.0):
                        used = pref
                        break
            cls_u = rank_answer_clusters(used, tt, max_chars=256)
            u_pred = cls_u[0].answer if cls_u else None
            c3_accs.append(int(answers_equivalent_v5(u_pred, gold, tt)) if u_pred is not None else 0)
            c3_toks.append(sum(p["n_tokens"] for p in used))
            c3_stops.append(len(used))

        mv_full_tok = sum(mv_toks[max_k]) / n
        c3_avg_tok = sum(c3_toks) / n
        split_priors = {
            sk: {"n": len(ys), "acc": sum(ys) / len(ys)} for sk, ys in sorted(split_hits.items())
        }
        out[str(cap)] = {
            "cap": cap,
            "n": n,
            "avg_at_1": sum(all_path_cor) / max(len(all_path_cor), 1),
            "avg_tok_per_path": sum(all_path_tok) / max(len(all_path_tok), 1),
            "trunc_frac": trunc_cnt / max(len(all_path_cor), 1),
            "loop_frac": loop_cnt / max(len(all_path_cor), 1),
            "oracle_pass_k": oracle_hits / n,
            "mv_full_acc": sum(mv_accs[max_k]) / n,
            "mv_full_tok": mv_full_tok,
            "adapt_c3_lock": {
                "acc": sum(c3_accs) / n,
                "avg_tokens": c3_avg_tok,
                "avg_paths": sum(c3_stops) / n,
                "token_savings_pct": 100.0 * (1.0 - c3_avg_tok / mv_full_tok) if mv_full_tok > 0 else 0.0,
            },
            "mv_curve": {
                str(m): {"acc": sum(mv_accs[m]) / n, "avg_tokens": sum(mv_toks[m]) / n}
                for m in range(1, max_k + 1)
            },
            "split_priors": split_priors,
        }
    return out


def extract_verdict_strict(text: str, prompt_opened_think: bool = False) -> Optional[int]:
    """Extract verdict ``1`` or ``2`` strictly from closed post-`</think>` output."""
    if not text:
        return None
    _, body, has_close = split_think_and_answer(text, prompt_opened_think=prompt_opened_think)
    if (prompt_opened_think or "<think>" in text) and not has_close:
        return None
    if not body:
        return None
    m = re.findall(r"FINAL_VERDICT\s*:\s*(?:\\boxed\s*\{\s*([12])\s*\}|([12])(?![0-9]))", body, flags=re.IGNORECASE)
    if m:
        g1, g2 = m[-1]
        return int(g1 or g2)
    bx = re.findall(r"\\boxed\s*\{\s*(?:Candidate\s*)?([12])\s*\}", body, flags=re.IGNORECASE)
    return int(bx[-1]) if bx else None


def _logit(p: float, eps: float = 0.02) -> float:
    pc = min(max(p, eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def _paired_mcnemar_exact(acc_a: Sequence[int], acc_b: Sequence[int]) -> Dict[str, Any]:
    n = len(acc_a)
    if n == 0:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n10": 0, "n01": 0, "mcnemar_p": 1.0}
    diffs = [int(a) - int(b) for a, b in zip(acc_a, acc_b)]
    md = sum(diffs) / n
    rng = random.Random(42)
    bm = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    n10 = sum(1 for a, b in zip(acc_a, acc_b) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(acc_a, acc_b) if a == 0 and b == 1)
    nd = n10 + n01
    if nd == 0:
        pv = 1.0
    elif nd <= 500:
        pv = min(1.0, 2.0 * sum(math.comb(nd, k) for k in range(min(n10, n01) + 1)) * (0.5 ** nd))
    else:
        z = (abs(n10 - n01) - 1.0) / math.sqrt(nd)
        pv = math.erfc(max(z, 0.0) / math.sqrt(2.0))
    return {"diff": md, "ci_lo": bm[int(0.025 * 2000)], "ci_hi": bm[min(1999, int(0.975 * 2000))], "n10": n10, "n01": n01, "mcnemar_p": pv}


def compute_genrm_diagnostics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact `(p_j, rho, b, m)` on close-split GenRM records."""
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "mixed_pairs": 0,
            "valid_pair_rate": 0.0,
            "forced_close_rate": 0.0,
            "p_j": None,
            "rho": None,
            "pos_bias_b": None,
            "m_equiv_mv": None,
            "both_agree_overturn": 0,
            "overturn_wins": 0,
            "overturn_losses": 0,
        }

    valid_pairs = 0
    forced_calls = 0
    total_calls = 0
    slot1_picks = 0
    mixed_pairs = 0
    e1_hits = 0
    e2_hits = 0
    both_hits = 0
    both_agree_overturn = 0
    ot_wins = 0
    ot_losses = 0
    tok_genrm = 0.0
    tok_trace = 0.0

    for r in records:
        v12, v21 = r.get("v12"), r.get("v21")
        total_calls += 2
        if r.get("forced_12"):
            forced_calls += 1
        if r.get("forced_21"):
            forced_calls += 1
        tok_genrm += float(r.get("tokens_genrm", 0.0))
        tok_trace += float(r.get("avg_trace_tok", 1.0))

        if v12 in (1, 2) and v21 in (1, 2):
            valid_pairs += 1
            slot1_picks += (1 if v12 == 1 else 0) + (1 if v21 == 1 else 0)
            mv_ok = bool(answers_equivalent_v5(r["mv_ans"], r["gold"], r["task_type"]))
            ru_ok = bool(answers_equivalent_v5(r["runner_up"], r["gold"], r["task_type"]))
            if mv_ok ^ ru_ok:
                mixed_pairs += 1
                h1 = (v12 == 1 and mv_ok) or (v12 == 2 and ru_ok)
                h2 = (v21 == 1 and ru_ok) or (v21 == 2 and mv_ok)
                e1_hits += int(h1)
                e2_hits += int(h2)
                both_hits += int(h1 and h2)

            if v12 == 2 and v21 == 1:
                both_agree_overturn += 1
                if ru_ok and not mv_ok:
                    ot_wins += 1
                elif mv_ok and not ru_ok:
                    ot_losses += 1

    if mixed_pairs > 0:
        p1 = e1_hits / mixed_pairs
        p2 = e2_hits / mixed_pairs
        p_j = 0.5 * (p1 + p2)
        p_both = both_hits / mixed_pairs
        denom = math.sqrt(max(p1 * (1.0 - p1) * p2 * (1.0 - p2), 0.0))
        rho = max(-1.0, min(1.0, (p_both - p1 * p2) / denom)) if denom > 1e-6 else None
    else:
        p_j, rho = None, None

    pos_bias_b = (slot1_picks / (2.0 * valid_pairs) - 0.5) if valid_pairs > 0 else None
    m_equiv = (tok_genrm / tok_trace) if tok_trace > 0 else None
    return {
        "n": n,
        "mixed_pairs": mixed_pairs,
        "valid_pair_rate": valid_pairs / n,
        "forced_close_rate": forced_calls / max(total_calls, 1),
        "p_j": p_j,
        "rho": rho,
        "pos_bias_b": pos_bias_b,
        "m_equiv_mv": m_equiv,
        "both_agree_overturn": both_agree_overturn,
        "overturn_wins": ot_wins,
        "overturn_losses": ot_losses,
    }


def _default_split_prior(margin: int) -> float:
    if margin <= 0:
        return 0.50
    if margin == 1:
        return 0.62
    return 0.70


def _genrm_signal_toward_ru(r: Dict[str, Any]) -> float:
    """Positive values favor runner_up, negative values favor mv_ans."""
    if r.get("logodds_12_ru") is not None and r.get("logodds_21_ru") is not None:
        return 0.5 * (float(r["logodds_12_ru"]) + float(r["logodds_21_ru"]))
    v12, v21 = r.get("v12"), r.get("v21")
    if v12 not in (1, 2) or v21 not in (1, 2):
        return 0.0
    s1 = 1.0 if v12 == 2 else -1.0
    s2 = 1.0 if v21 == 1 else -1.0
    return 0.5 * (s1 + s2)


def fit_bayes_fusion_oof(
    records: Sequence[Dict[str, Any]],
    split_priors: Optional[Dict[str, Dict[str, Any]]] = None,
    n_folds: int = 5,
    seed: int = 42,
    alpha_grid: Sequence[float] = ALPHA_GRID,
    prior_strength_m0: float = 10.0,
) -> Dict[str, Any]:
    """5-fold OOF Bayes log-odds fusion with strict in-fold Beta-smoothed priors.

    Overturns MV iff ``alpha > 0``, ``s_genrm > 0``, and ``alpha * s_genrm > logit(r(split))``.
    Any external ``split_priors`` argument is intentionally ignored during CV to guarantee
    zero validation leakage.
    """
    _ = split_priors
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "mv_acc": 0.0,
            "oof_acc": 0.0,
            "fold_alphas": [],
            "locked_alpha": 0.0,
            "ci_vs_mv": _paired_mcnemar_exact([], []),
            "verdict": "NO_GO",
            "valid_pair_rate": 0.0,
            "locked_split_priors": {},
            "gate_reasons": ["n == 0"],
            "oof_hits_by_id": {},
        }

    mv_hits = [int(bool(answers_equivalent_v5(r["mv_ans"], r["gold"], r["task_type"]))) for r in records]
    ru_hits = [int(bool(answers_equivalent_v5(r["runner_up"], r["gold"], r["task_type"]))) for r in records]
    sigs = [_genrm_signal_toward_ru(r) for r in records]
    valid_pair_rate = sum(
        1 for r in records if r.get("v12") in (1, 2) and r.get("v21") in (1, 2)
    ) / n

    def _fit_fold_priors(tr_idxs: Sequence[int]) -> Tuple[Dict[str, Dict[str, Any]], List[float]]:
        counts: Dict[str, List[int]] = {}
        for i in tr_idxs:
            sk = str(records[i].get("split_key", ""))
            entry = counts.setdefault(sk, [0, 0])
            entry[0] += 1
            entry[1] += mv_hits[i]
        priors_out: Dict[str, Dict[str, Any]] = {}
        for sk in {str(r.get("split_key", "")) for r in records}:
            # Derive margin for this split_key from records
            margins = [int(r.get("margin", 0)) for r in records if str(r.get("split_key", "")) == sk]
            margin = margins[0] if margins else 0
            tr_n, tr_h = counts.get(sk, [0, 0])
            if margin <= 0:
                p = 0.50
            else:
                p0 = _default_split_prior(margin)
                p = max(0.50, (tr_h + prior_strength_m0 * p0) / (tr_n + prior_strength_m0))
            priors_out[sk] = {"n": tr_n, "acc": p, "margin": margin}
        prior_logits = [_logit(priors_out[str(r.get("split_key", ""))]["acc"]) for r in records]
        return priors_out, prior_logits

    def _eval_alpha(idxs: Sequence[int], alpha: float, prior_logits: Sequence[float]) -> List[int]:
        out = []
        for i in idxs:
            # Never overturn MV when signal is zero/negative (tie, disagreement, or parse fail)
            pick_ru = (alpha > 0.0) and (sigs[i] > 0.0) and ((alpha * sigs[i]) > prior_logits[i])
            out.append(ru_hits[i] if pick_ru else mv_hits[i])
        return out

    order = list(range(n))
    random.Random(seed).shuffle(order)
    eff_folds = min(n_folds, n)
    oof_preds = [0] * n
    fold_alphas: List[float] = []
    for f in range(eff_folds):
        val_idxs = [order[j] for j in range(n) if j % eff_folds == f]
        tr_idxs = [order[j] for j in range(n) if j % eff_folds != f]
        _, fold_pl = _fit_fold_priors(tr_idxs)
        best_a = 0.0
        best_acc = -1.0
        for a in alpha_grid:
            acc_a = sum(_eval_alpha(tr_idxs, a, fold_pl)) / max(len(tr_idxs), 1)
            if acc_a > best_acc + 1e-12:
                best_acc, best_a = acc_a, a
        fold_alphas.append(best_a)
        for i, h in zip(val_idxs, _eval_alpha(val_idxs, best_a, fold_pl)):
            oof_preds[i] = h

    # Full-DEV locked priors & alpha (exported to Run 5B only if gate passes)
    locked_priors, full_pl = _fit_fold_priors(list(range(n)))
    locked_a, locked_acc = 0.0, -1.0
    for a in alpha_grid:
        acc_a = sum(_eval_alpha(list(range(n)), a, full_pl)) / n
        if acc_a > locked_acc + 1e-12:
            locked_acc, locked_a = acc_a, a

    ci = _paired_mcnemar_exact(oof_preds, mv_hits)
    gate_reasons: List[str] = []
    if not (ci["diff"] > 0.02):
        gate_reasons.append(f"diff={ci['diff']:+.4f} <= +0.02")
    if not (ci["ci_lo"] > 0.0):
        gate_reasons.append(f"ci_lo={ci['ci_lo']:+.4f} <= 0.0")
    if not (ci["mcnemar_p"] < 0.01):
        gate_reasons.append(f"mcnemar_p={ci['mcnemar_p']:.4f} >= 0.01")
    if not (valid_pair_rate >= 0.85):
        gate_reasons.append(f"valid_pair_rate={valid_pair_rate:.3f} < 0.85")
    verdict = "GO" if not gate_reasons else "NO_GO"
    oof_hits_by_id = {str(records[i].get("id", i)): int(oof_preds[i]) for i in range(n)}
    return {
        "n": n,
        "mv_acc": sum(mv_hits) / n,
        "oof_acc": sum(oof_preds) / n,
        "fold_alphas": fold_alphas,
        "locked_alpha": locked_a,
        "ci_vs_mv": ci,
        "verdict": verdict,
        "valid_pair_rate": valid_pair_rate,
        "locked_split_priors": locked_priors,
        "gate_reasons": gate_reasons,
        "oof_hits_by_id": oof_hits_by_id,
    }


def evaluate_full_dev_iso_token(
    dev_records: Sequence[Dict[str, Any]],
    gm_variant_records: Sequence[Dict[str, Any]],
    oof_hits_by_id: Dict[str, int],
    cap: int,
) -> Dict[str, Any]:
    """Compare full-DEV ``MV@k`` vs ``MV@k + Gated GenRM (OOF)`` on accuracy and total tokens."""
    n = len(dev_records)
    if n == 0:
        return {
            "n": 0,
            "cap": cap,
            "mv_acc": 0.0,
            "mv_avg_tokens": 0.0,
            "gated_oof_acc": 0.0,
            "gated_avg_tokens": 0.0,
            "extra_tok_pct": 0.0,
            "ci_vs_mv": _paired_mcnemar_exact([], []),
            "iso_token_beats_mv_k": None,
            "iso_token_ref": None,
        }

    gm_by_id = {str(r["id"]): r for r in gm_variant_records}
    max_k = max((len(it.get("paths", [])) for it in dev_records), default=1)
    mv_curve_hits: Dict[int, List[int]] = {m: [] for m in range(1, max_k + 1)}
    mv_curve_toks: Dict[int, List[int]] = {m: [] for m in range(1, max_k + 1)}
    gated_hits: List[int] = []
    gated_toks: List[float] = []

    for it in dev_records:
        iid = str(it["id"])
        tt = it["task_type"]
        gold = it["gold"]
        cap_paths = [_path_at_cap(p, cap) for p in it.get("paths", [])]
        for m in range(1, max_k + 1):
            pref = cap_paths[:m]
            cls_m = rank_answer_clusters(pref, tt, max_chars=256)
            pm = cls_m[0].answer if cls_m else None
            mv_curve_hits[m].append(int(answers_equivalent_v5(pm, gold, tt)) if pm is not None else 0)
            mv_curve_toks[m].append(sum(int(p["n_tokens"]) for p in pref))

        mv_h = mv_curve_hits[max_k][-1]
        mv_t = float(mv_curve_toks[max_k][-1])
        gr = gm_by_id.get(iid)
        if gr is not None and iid in oof_hits_by_id:
            gated_hits.append(int(oof_hits_by_id[iid]))
            gated_toks.append(mv_t + float(gr.get("tokens_genrm", 0.0)))
        else:
            gated_hits.append(mv_h)
            gated_toks.append(mv_t)

    mv_acc = sum(mv_curve_hits[max_k]) / n
    mv_tok = sum(mv_curve_toks[max_k]) / n
    g_acc = sum(gated_hits) / n
    g_tok = sum(gated_toks) / n
    extra_pct = 100.0 * (g_tok - mv_tok) / mv_tok if mv_tok > 0 else 0.0

    # Find highest m on MV@1..k whose avg tokens <= gated_avg_tokens
    iso_ref = None
    iso_beats = None
    for m in range(1, max_k + 1):
        m_tok = sum(mv_curve_toks[m]) / n
        if m_tok <= g_tok + 1e-6:
            iso_ref = {"m": m, "acc": sum(mv_curve_hits[m]) / n, "avg_tokens": m_tok}
    if iso_ref is not None:
        iso_beats = g_acc > iso_ref["acc"]

    return {
        "n": n,
        "cap": cap,
        "mv_acc": mv_acc,
        "mv_avg_tokens": mv_tok,
        "gated_oof_acc": g_acc,
        "gated_avg_tokens": g_tok,
        "extra_tok_pct": extra_pct,
        "ci_vs_mv": _paired_mcnemar_exact(gated_hits, mv_curve_hits[max_k]),
        "iso_token_beats_mv_k": iso_beats,
        "iso_token_ref": iso_ref,
    }
