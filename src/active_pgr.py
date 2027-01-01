"""Step-2 active verification utilities (Qwen4-Active-PGR v4).

Covers all three single-GPU tracks with zero benchmark leakage:
  1. Track 1 (Reasoning): adaptive stopping, top-2 clustering, symmetric prosecutor
     verdict aggregation, and sandboxed Python/SymPy verifier execution.
  2. Track 2 (Code / BigCodeBench): SmokeStatus enum, docstring-only smoke probe
     parsing & isolated execution, zero-leak smoke-matrix sanitization, and EFIR
     candidate selection.
  3. Track 3 (Open-Ended / HealthBench): schema-resilient row normalization,
     rubric-grade parsing, positive/negative clipped scoring, and continuous
     paired bootstrap CIs with exact two-sided sign test.
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from grader import answers_equivalent
except ImportError:  # pragma: no cover - fallback when imported as src.active_pgr
    from src.grader import answers_equivalent


# ---------------------------------------------------------------------------
# Shared text / math helpers
# ---------------------------------------------------------------------------


def split_think_and_answer(text: str) -> Tuple[str, str]:
    """Split Qwen4 `<think>...</think>` trace from final answer body."""
    if not text:
        return "", ""
    if "</think>" in text:
        think, ans = text.rsplit("</think>", 1)
        return think.replace("<think>", "").strip(), ans.strip()
    if "<think>" in text:
        return text.replace("<think>", "").strip(), ""
    return "", text.strip()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        proc.wait(timeout=2)
    except Exception:
        pass


def _make_sandbox_env(workdir: str) -> Dict[str, str]:
    """Build a scrubbed minimal environment for running untrusted LLM-generated code."""
    keep_keys = ("PATH", "LANG", "LC_ALL", "SYSTEMROOT", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
    env = {k: os.environ[k] for k in keep_keys if k in os.environ}
    env["HOME"] = workdir
    env["TMPDIR"] = workdir
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def compute_lp_telemetry(raw_text: str, token_lps: Sequence[float], finish_reason: str = "stop") -> List[float]:
    """9 zero-extra-prefill telemetry features computed strictly from token logprobs."""
    think_t, ans_t = split_think_and_answer(raw_text)
    vals = sorted(float(x) for x in token_lps if x is not None and math.isfinite(float(x)))
    if not vals:
        vals = [0.0]
    n = len(vals)
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / n
    p10 = vals[max(0, int(0.10 * (n - 1)))]
    p05 = vals[max(0, int(0.05 * (n - 1)))]
    n_wait = float(
        len(re.findall(r"\b(?:wait|hmm|actually|alternatively|recheck|let me double check)\b", think_t.lower()))
    )
    return [
        mean,
        math.sqrt(var),
        p10,
        p05,
        vals[0],
        math.log1p(len(think_t.split())),
        math.log1p(len(ans_t.split())),
        math.log1p(n_wait),
        1.0 if finish_reason == "length" else 0.0,
    ]


# ---------------------------------------------------------------------------
# Track 1: Adaptive Stopping, Symmetric Prosecutor & Python/SymPy Sandbox
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateSummary:
    """Clustered answer candidate and its best representative trace excerpt."""

    answer: str
    votes: int
    rep_index: int
    rep_score: float
    excerpt: str


def _build_trace_excerpt(raw_text: str, max_chars: int = 2400) -> str:
    think_t, ans_t = split_think_and_answer(raw_text)
    ans_clean = ans_t.strip()
    if len(ans_clean) >= 350 or not think_t:
        return (ans_clean or think_t)[-max_chars:].strip()
    budget_think = max(0, max_chars - len(ans_clean) - 32)
    think_tail = think_t[-budget_think:].strip() if budget_think > 0 else ""
    if think_tail:
        return f"[Reasoning excerpt]\n{think_tail}\n\n[Final response]\n{ans_clean}".strip()[:max_chars]
    return ans_clean[:max_chars]


def _path_lp_score(path: Dict[str, Any]) -> float:
    feats = path.get("lp_feats")
    if isinstance(feats, Sequence) and len(feats) >= 3:
        # Combine mean logprob and p10 tail logprob
        return float(feats[0]) + 0.5 * float(feats[2])
    raw_lps = path.get("token_lps")
    if isinstance(raw_lps, Sequence) and raw_lps:
        vals = sorted(float(x) for x in raw_lps if x is not None and math.isfinite(float(x)))
        if vals:
            mean = sum(vals) / len(vals)
            p10 = vals[max(0, int(0.10 * (len(vals) - 1)))]
            return mean + 0.5 * p10
    if path.get("lp_score") is not None:
        return float(path["lp_score"])
    return -999.0


def select_top2_candidates(
    paths: Sequence[Dict[str, Any]],
    task_type: str,
    max_chars: int = 2400,
) -> Optional[Tuple[CandidateSummary, CandidateSummary]]:
    """Cluster path answers and return top-2 distinct candidates with best trace summaries.

    Returns ``None`` if fewer than 2 distinct valid answers exist.
    """
    clusters: List[Dict[str, Any]] = []
    for idx, p in enumerate(paths):
        ans = p.get("answer")
        if ans is None or not str(ans).strip():
            continue
        ans_s = str(ans).strip()
        truncated = p.get("finish_reason") == "length" or bool(p.get("truncated", False))
        lp_score = _path_lp_score(p)
        rank_key = (0 if truncated else 1, lp_score, -idx)

        matched = None
        for cl in clusters:
            if answers_equivalent(ans_s, cl["answer"], task_type):
                matched = cl
                break
        if matched is None:
            clusters.append({
                "answer": ans_s,
                "votes": 1,
                "best_idx": idx,
                "best_key": rank_key,
                "best_score": lp_score,
                "best_text": str(p.get("raw_text") or p.get("text") or ans_s),
            })
        else:
            matched["votes"] += 1
            if rank_key > matched["best_key"]:
                matched["best_idx"] = idx
                matched["best_key"] = rank_key
                matched["best_score"] = lp_score
                matched["best_text"] = str(p.get("raw_text") or p.get("text") or ans_s)

    if len(clusters) < 2:
        return None

    clusters.sort(key=lambda c: (-c["votes"], -c["best_key"][0], -c["best_score"], c["best_idx"]))
    out: List[CandidateSummary] = []
    for cl in clusters[:2]:
        out.append(
            CandidateSummary(
                answer=cl["answer"],
                votes=cl["votes"],
                rep_index=cl["best_idx"],
                rep_score=cl["best_score"],
                excerpt=_build_trace_excerpt(cl["best_text"], max_chars=max_chars),
            )
        )
    return out[0], out[1]


def _majority_vote_answer(answers: Sequence[Optional[str]], task_type: str) -> Optional[str]:
    clusters: List[List[Any]] = []
    for ans in answers:
        if ans is None or not str(ans).strip():
            continue
        ans_s = str(ans).strip()
        for cl in clusters:
            if answers_equivalent(ans_s, cl[0], task_type):
                cl[1] += 1
                break
        else:
            clusters.append([ans_s, 1])
    if not clusters:
        return None
    clusters.sort(key=lambda c: -c[1])
    return str(clusters[0][0])


def _fit_logreg_l2(
    xs: Sequence[Sequence[float]],
    ys: Sequence[int],
    l2: float = 1.0,
    lr: float = 0.15,
    steps: int = 250,
) -> Tuple[List[float], List[float], List[float], float]:
    """Standardize features and fit L2-regularized binary logistic regression."""
    if not xs:
        return [], [], [], 0.0
    d = len(xs[0])
    n = len(xs)
    means = [sum(row[j] for row in xs) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in xs) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    zn = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in xs]
    w = [0.0] * d
    b = 0.0
    pos = sum(ys)
    if 0 < pos < n:
        b = math.log(pos / (n - pos))
    for _ in range(steps):
        gw = [l2 * wj / n for wj in w]
        gb = 0.0
        for row, y in zip(zn, ys):
            z = b + sum(wj * xj for wj, xj in zip(w, row))
            diff = _sigmoid(z) - y
            for j in range(d):
                gw[j] += diff * row[j] / n
            gb += diff / n
        for j in range(d):
            w[j] -= lr * gw[j]
        b -= lr * gb
    return means, stds, w, b


def _predict_logreg(
    row: Sequence[float],
    means: Sequence[float],
    stds: Sequence[float],
    w: Sequence[float],
    b: float,
) -> float:
    if not w:
        return 0.5
    z = b + sum(wj * (float(xj) - mj) / sj for wj, xj, mj, sj in zip(w, row, means, stds))
    return _sigmoid(z)


def _calibrate_precision_threshold(probs: Sequence[float], labels: Sequence[int], target_precision: float = 0.98) -> float:
    """Choose the lowest probability threshold achieving >= target_precision (with >= 5 hits)."""
    candidates = sorted(set(probs))
    for thr in candidates:
        hits = [y for p, y in zip(probs, labels) if p >= thr]
        if len(hits) >= 5 and (sum(hits) / len(hits)) >= target_precision:
            return thr
    return 1.01  # never trigger if calibration fold cannot meet precision target


def _path_tokens(p: Dict[str, Any]) -> int:
    if p.get("n_tokens") is not None:
        return int(p["n_tokens"])
    return max(1, int(len(str(p.get("raw_text") or "").split()) * 1.3))


def simulate_adaptive_stopping(
    items: Sequence[Dict[str, Any]],
    k_consensus: int = 3,
    min_k_conf: int = 2,
    target_precision: float = 0.98,
) -> Dict[str, Any]:
    """Zero-eval-peeking early stopping replay over pre-sampled `k` paths.

    Each item must have ``task_type``, ``gold``, and ``paths`` (list of dicts with
    ``answer``, ``correct``, ``n_tokens``, and optional ``lp_feats``).

    Evaluates:
      - ``consensus_3``: stop at ``k_consensus`` if all agree, or ``k_consensus+1`` if all agree, else full ``k``.
      - ``oof_conf_k2``: 2-fold OOF logistic regression on 9 logprob-tail features;
        stops at ``min_k_conf`` when the first ``min_k_conf`` paths agree AND mean
        predicted correctness meets the opposite-fold threshold for ``>= target_precision``
        (otherwise falls back to ``consensus_3``).
    """
    n = len(items)
    if n == 0:
        return {"n": 0, "mv_full": {}, "consensus_3": {}, "oof_conf_k2": {}, "token_matched_mv": {}}

    def _summarize(accs: List[int], toks: List[int]) -> Dict[str, float]:
        return {
            "acc": sum(accs) / n,
            "avg_tokens": sum(toks) / n,
        }

    # Full MV@k
    full_accs, full_toks, full_ks = [], [], []
    for it in items:
        paths = it.get("paths", [])
        tt = it["task_type"]
        gold = it["gold"]
        pred = _majority_vote_answer([p.get("answer") for p in paths], tt)
        full_accs.append(1 if (pred is not None and answers_equivalent(pred, gold, tt)) else 0)
        full_toks.append(sum(_path_tokens(p) for p in paths))
        full_ks.append(len(paths))

    # Rule 1: consensus_3
    c3_accs, c3_toks, c3_stops = [], [], []
    for it in items:
        paths = it.get("paths", [])
        tt = it["task_type"]
        gold = it["gold"]
        used = paths
        for m in (k_consensus, k_consensus + 1):
            if len(paths) >= m:
                ans_m = [p.get("answer") for p in paths[:m]]
                if ans_m[0] is not None and str(ans_m[0]).strip() and all(answers_equivalent(a, ans_m[0], tt) for a in ans_m[1:]):
                    used = paths[:m]
                    break
        pred = _majority_vote_answer([p.get("answer") for p in used], tt)
        c3_accs.append(1 if (pred is not None and answers_equivalent(pred, gold, tt)) else 0)
        c3_toks.append(sum(_path_tokens(p) for p in used))
        c3_stops.append(len(used))

    # Rule 2: 2-fold OOF logistic regression on 9 logprob-tail features
    has_feats = any(
        isinstance(p.get("lp_feats"), Sequence) and len(p["lp_feats"]) >= 1
        for it in items
        for p in it.get("paths", [])
    )
    oof_accs, oof_toks, oof_k2_fires = [], [], 0
    if has_feats:
        fold_ids = [i % 2 for i in range(n)]
        models: Dict[int, Tuple[List[float], List[float], List[float], float, float]] = {}
        for hold in (0, 1):
            xs_tr, ys_tr = [], []
            for i, it in enumerate(items):
                if fold_ids[i] == hold:
                    continue
                for p in it.get("paths", []):
                    lf = p.get("lp_feats")
                    if isinstance(lf, Sequence) and len(lf) >= 1:
                        xs_tr.append([float(v) for v in lf])
                        ys_tr.append(1 if p.get("correct") else 0)
            means, stds, w, b = _fit_logreg_l2(xs_tr, ys_tr)
            # Calibrate threshold on agreeing first-min_k_conf prefixes of training fold
            tr_probs, tr_labels = [], []
            for i, it in enumerate(items):
                if fold_ids[i] == hold:
                    continue
                paths = it.get("paths", [])
                if len(paths) < min_k_conf:
                    continue
                pref = paths[:min_k_conf]
                ans_m = [p.get("answer") for p in pref]
                tt = it["task_type"]
                if ans_m[0] is None or not str(ans_m[0]).strip() or not all(answers_equivalent(a, ans_m[0], tt) for a in ans_m[1:]):
                    continue
                lfs = [p.get("lp_feats") for p in pref]
                if not all(isinstance(lf, Sequence) and len(lf) >= 1 for lf in lfs):
                    continue
                mp = sum(_predict_logreg(lf, means, stds, w, b) for lf in lfs) / len(lfs)
                tr_probs.append(mp)
                tr_labels.append(1 if answers_equivalent(ans_m[0], it["gold"], tt) else 0)
            thr = _calibrate_precision_threshold(tr_probs, tr_labels, target_precision=target_precision)
            models[hold] = (means, stds, w, b, thr)

        for i, it in enumerate(items):
            means, stds, w, b, thr = models[fold_ids[i]]
            paths = it.get("paths", [])
            tt = it["task_type"]
            gold = it["gold"]
            used = None
            if len(paths) >= min_k_conf:
                pref = paths[:min_k_conf]
                ans_m = [p.get("answer") for p in pref]
                if ans_m[0] is not None and str(ans_m[0]).strip() and all(answers_equivalent(a, ans_m[0], tt) for a in ans_m[1:]):
                    lfs = [p.get("lp_feats") for p in pref]
                    if all(isinstance(lf, Sequence) and len(lf) >= 1 for lf in lfs):
                        mp = sum(_predict_logreg(lf, means, stds, w, b) for lf in lfs) / len(lfs)
                        if mp >= thr:
                            used = pref
                            oof_k2_fires += 1
            if used is None:
                used = paths
                for m in (k_consensus, k_consensus + 1):
                    if len(paths) >= m:
                        ans_m = [p.get("answer") for p in paths[:m]]
                        if ans_m[0] is not None and str(ans_m[0]).strip() and all(answers_equivalent(a, ans_m[0], tt) for a in ans_m[1:]):
                            used = paths[:m]
                            break
            pred = _majority_vote_answer([p.get("answer") for p in used], tt)
            oof_accs.append(1 if (pred is not None and answers_equivalent(pred, gold, tt)) else 0)
            oof_toks.append(sum(_path_tokens(p) for p in used))
    else:
        oof_accs, oof_toks = list(c3_accs), list(c3_toks)

    # Token-matched fixed MV@m
    mv_full_summary = _summarize(full_accs, full_toks)
    c3_summary = _summarize(c3_accs, c3_toks)
    c3_summary["avg_paths"] = sum(c3_stops) / n
    c3_summary["token_savings_pct"] = (
        100.0 * (1.0 - c3_summary["avg_tokens"] / mv_full_summary["avg_tokens"])
        if mv_full_summary["avg_tokens"] > 0
        else 0.0
    )
    oof_summary = _summarize(oof_accs, oof_toks)
    oof_summary["k2_stop_frac"] = oof_k2_fires / n
    oof_summary["token_savings_pct"] = (
        100.0 * (1.0 - oof_summary["avg_tokens"] / mv_full_summary["avg_tokens"])
        if mv_full_summary["avg_tokens"] > 0
        else 0.0
    )

    max_k = max(full_ks) if full_ks else 1
    tm_rows = {}
    for m in range(1, max_k + 1):
        ma, mt = [], []
        for it in items:
            paths = it.get("paths", [])[:m]
            tt = it["task_type"]
            pred = _majority_vote_answer([p.get("answer") for p in paths], tt)
            ma.append(1 if (pred is not None and answers_equivalent(pred, it["gold"], tt)) else 0)
            mt.append(sum(_path_tokens(p) for p in paths))
        tm_rows[str(m)] = _summarize(ma, mt)

    return {
        "n": n,
        "mv_full": mv_full_summary,
        "consensus_3": c3_summary,
        "oof_conf_k2": oof_summary,
        "token_matched_mv": tm_rows,
        "per_item_c3_acc": c3_accs,
        "per_item_oof_acc": oof_accs,
        "per_item_mv_acc": full_accs,
    }


def extract_prosecutor_verdict(text: str) -> Optional[int]:
    """Extract ``1`` or ``2`` from ``FINAL_VERDICT: \\boxed{1|2}`` (no hallucination on truncated ``<think>``)."""
    if not text:
        return None
    if "<think>" in text and "</think>" not in text:
        return None
    _, body = split_think_and_answer(text)
    search_txt = body if body else text
    m = re.findall(r"FINAL_VERDICT\s*:\s*(?:\\boxed\s*\{\s*([12])\s*\}|([12])(?![0-9]))", search_txt, flags=re.IGNORECASE)
    if m:
        g1, g2 = m[-1]
        return int(g1 or g2)
    boxed = re.findall(r"\\boxed\s*\{\s*(?:Candidate\s*)?([12])\s*\}", search_txt, flags=re.IGNORECASE)
    if boxed:
        return int(boxed[-1])
    return None


def aggregate_symmetric_verdict(
    mv_ans: str,
    runner_up: str,
    verdict_12: Optional[int],
    verdict_21: Optional[int],
) -> Tuple[str, str]:
    """Require both swapped orders to agree before overturning ``mv_ans``.

    - Order (1=mv_ans, 2=runner_up): ``verdict_12 == 2`` votes for ``runner_up``.
    - Order (1=runner_up, 2=mv_ans): ``verdict_21 == 1`` votes for ``runner_up``.
    """
    if verdict_12 not in (1, 2) or verdict_21 not in (1, 2):
        return mv_ans, "position_bias_fallback"
    vote_12_ru = verdict_12 == 2
    vote_21_ru = verdict_21 == 1
    if vote_12_ru and vote_21_ru:
        return runner_up, "overturned"
    if (not vote_12_ru) and (not vote_21_ru):
        return mv_ans, "confirmed_mv"
    return mv_ans, "position_bias_fallback"


def run_python_verifier_sandbox(
    code: str,
    timeout: float = 8.0,
    max_output_chars: int = 1500,
) -> Tuple[bool, str]:
    """Execute generated Python/SymPy verifier script in an isolated, scrubbed process group."""
    if not code or not code.strip():
        return False, "empty_code"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "verify.py"
        out_p = Path(td) / "stdout.txt"
        err_p = Path(td) / "stderr.txt"
        # Do NOT prepend imports before `code` (breaks `from __future__ import ...` & shifts lines)
        fp.write_text(code + "\n")
        proc: Optional[subprocess.Popen[Any]] = None
        try:
            with open(out_p, "wb") as out_f, open(err_p, "wb") as err_f:
                proc = subprocess.Popen(
                    [sys.executable, str(fp)],
                    cwd=td,
                    env=_make_sandbox_env(td),
                    stdin=subprocess.DEVNULL,
                    stdout=out_f,
                    stderr=err_f,
                    start_new_session=True,
                )
                rc = proc.wait(timeout=timeout)
            stdout_s = out_p.read_text(errors="replace").strip()
            stderr_s = err_p.read_text(errors="replace").strip()
            combined = "\n".join(part for part in (stdout_s, stderr_s) if part)
            if len(combined) > max_output_chars:
                combined = combined[:max_output_chars] + "...[truncated]"
            return (rc == 0), (combined or ("ok" if rc == 0 else f"exit_{rc}"))
        except subprocess.TimeoutExpired:
            if proc is not None:
                _kill_process_group(proc)
            return False, f"TimeoutExpired after {timeout:.1f}s"
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                _kill_process_group(proc)
            return False, f"RunnerError: {exc}"
        finally:
            if proc is not None and proc.poll() is None:
                _kill_process_group(proc)


# ---------------------------------------------------------------------------
# Track 2: BigCodeBench Zero-Leak Execution-Feedback Iterative Repair (EFIR)
# ---------------------------------------------------------------------------


class SmokeStatus(str, Enum):
    PASS = "PASS"
    CRASH_CANDIDATE = "CRASH_CANDIDATE"
    CRASH_HARNESS = "CRASH_HARNESS"
    ASSERT_FAIL = "ASSERT_FAIL"
    TIMEOUT = "TIMEOUT"
    SYNTAX_ERROR = "SYNTAX_ERROR"


def parse_smoke_tests(raw_text: str, max_tests: int = 3) -> List[str]:
    """Extract standalone smoke probe snippets from model output.

    Supports ``# --- SMOKE k ---`` delimiters (preserving any shared preamble
    imports above the first marker), individual ``def smoke_k():`` functions,
    or separate fenced Python blocks.
    """
    if not raw_text or not raw_text.strip():
        return []
    _, body = split_think_and_answer(raw_text)
    text = body if body else raw_text

    py_fenced = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    fenced = py_fenced if py_fenced else re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    if len(fenced) >= 2 and not any(re.search(r"#\s*-+\s*SMOKE\s+\d+", b, flags=re.IGNORECASE) for b in fenced):
        snippets = [textwrap.dedent(b).strip() for b in fenced if b.strip()]
        return [s for s in snippets if _is_valid_python(s)][:max_tests]

    source = textwrap.dedent(fenced[-1]).strip() if fenced else textwrap.dedent(text).strip()
    marker_re = re.compile(r"(?m)^\s*#\s*-+\s*SMOKE\s+\d+\s*-*\s*$", flags=re.IGNORECASE)
    markers = list(marker_re.finditer(source))
    if markers:
        preamble = source[: markers[0].start()].strip()
        out: List[str] = []
        for idx, m in enumerate(markers):
            end = markers[idx + 1].start() if idx + 1 < len(markers) else len(source)
            chunk = textwrap.dedent(source[m.end() : end]).strip()
            if not chunk:
                continue
            combined = f"{preamble}\n\n{chunk}" if preamble else chunk
            if _is_valid_python(combined):
                out.append(combined)
            elif _is_valid_python(chunk):
                out.append(chunk)
        if out:
            return out[:max_tests]

    # Fallback: extract top-level `def smoke_N(...): ...` blocks (preserve preamble + actually invoke fn)
    fn_matches = list(re.finditer(r"(?m)^def\s+(smoke_\w*)\s*\([^)]*\)\s*:", source))
    if fn_matches:
        preamble = source[: fn_matches[0].start()].strip()
        out = []
        for idx, m in enumerate(fn_matches[:max_tests]):
            end = fn_matches[idx + 1].start() if idx + 1 < len(fn_matches) else len(source)
            block = textwrap.dedent(source[m.start() : end]).strip()
            fn_name = m.group(1)
            after_def = block.split("\n", 1)[1] if "\n" in block else ""
            already_called = bool(re.search(rf"(?m)^{re.escape(fn_name)}\s*\(", after_def))
            body_with_call = block if already_called else f"{block}\n{fn_name}()"
            candidate = f"{preamble}\n\n{body_with_call}" if preamble else body_with_call
            if _is_valid_python(candidate):
                out.append(candidate)
            elif _is_valid_python(body_with_call):
                out.append(body_with_call)
        if out:
            return out

    return [source] if _is_valid_python(source) else []


def _is_valid_python(src: str) -> bool:
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def _classify_traceback(tb_text: str, exc_type: str, cand_file: str, smoke_file: str = "smoke_case.py") -> SmokeStatus:
    if exc_type in ("SyntaxError", "IndentationError"):
        return SmokeStatus.SYNTAX_ERROR
    frames = re.findall(r'File "([^"]+)", line \d+', tb_text)
    if frames:
        for frame_path in reversed(frames):
            base = os.path.basename(frame_path)
            if base == cand_file:
                return SmokeStatus.CRASH_CANDIDATE
            if base == smoke_file:
                return SmokeStatus.ASSERT_FAIL if exc_type == "AssertionError" else SmokeStatus.CRASH_HARNESS
    if exc_type == "AssertionError":
        return SmokeStatus.ASSERT_FAIL
    return SmokeStatus.CRASH_HARNESS


def run_smoke_probe_sandbox(
    code: Optional[str],
    smoke_snippets: Sequence[str],
    timeout: float = 6.0,
    max_tb_chars: int = 800,
) -> Dict[str, Any]:
    """Run candidate ``code`` against each smoke snippet in isolated, scrubbed process groups."""
    n_tests = len(smoke_snippets)
    if not code or not code.strip() or not _is_valid_python(code):
        return {
            "syntax_ok": False,
            "statuses": [SmokeStatus.SYNTAX_ERROR.value] * n_tests,
            "tracebacks": ["SyntaxError in candidate code."] * n_tests,
        }

    cand_filename = "candidate.py"
    smoke_filename = "smoke_case.py"
    harness_filename = "smoke_harness.py"
    statuses: List[str] = []
    tracebacks: List[str] = []

    with tempfile.TemporaryDirectory() as td:
        cand_path = Path(td) / cand_filename
        # Do NOT prepend imports before `code` (breaks `from __future__ import ...` & shifts lines)
        cand_path.write_text(code + "\n")
        for idx, snippet in enumerate(smoke_snippets):
            smoke_path = Path(td) / smoke_filename
            smoke_path.write_text(snippet + "\n")
            harness_path = Path(td) / harness_filename
            res_path = Path(td) / f"res_{idx}.json"
            harness_src = (
                "import importlib.util as _ilu, json as _json, os as _os, sys as _sys, traceback as _tb\n"
                "_os.environ['MPLBACKEND'] = 'Agg'\n"
                "_sys.path.insert(0, _os.getcwd())\n"
                f"_RES = {repr(str(res_path))}\n"
                "def _write(st, et, tb):\n"
                "    with open(_RES, 'w') as _f:\n"
                "        _f.write(_json.dumps({'status': st, 'exc_type': et, 'tb': tb}))\n"
                "try:\n"
                f"    _spec = _ilu.spec_from_file_location('candidate', {repr(cand_filename)})\n"
                "    _mod = _ilu.module_from_spec(_spec)\n"
                "    _sys.modules['candidate'] = _mod\n"
                "    _spec.loader.exec_module(_mod)\n"
                "except BaseException as _e:\n"
                "    if isinstance(_e, KeyboardInterrupt):\n"
                "        raise\n"
                "    _write('CRASH_CANDIDATE', type(_e).__name__, _tb.format_exc())\n"
                "    raise SystemExit(0)\n"
                "_ns = {k: v for k, v in vars(_mod).items() if not k.startswith('__')}\n"
                "_ns['__name__'] = '__main__'\n"
                "try:\n"
                f"    _src = open({repr(smoke_filename)}, 'r').read()\n"
                f"    exec(compile(_src, {repr(smoke_filename)}, 'exec'), _ns)\n"
                "    _write('PASS', '', '')\n"
                "except BaseException as _e:\n"
                "    if isinstance(_e, KeyboardInterrupt):\n"
                "        raise\n"
                "    _write('ERR', type(_e).__name__, _tb.format_exc())\n"
            )
            harness_path.write_text(harness_src)
            proc: Optional[subprocess.Popen[Any]] = None
            try:
                proc = subprocess.Popen(
                    [sys.executable, str(harness_path)],
                    cwd=td,
                    env=_make_sandbox_env(td),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                proc.wait(timeout=timeout)
                if not res_path.exists():
                    statuses.append(SmokeStatus.CRASH_HARNESS.value)
                    tracebacks.append("No result JSON produced (process exited abnormally).")
                    continue
                payload = json.loads(res_path.read_text(errors="replace"))
                st = payload.get("status", "ERR")
                full_tb = str(payload.get("tb", "")).strip()
                # Classify on FULL traceback BEFORE truncating for prompt display
                if st == "PASS":
                    cls = SmokeStatus.PASS
                elif st == "CRASH_CANDIDATE":
                    cls = SmokeStatus.CRASH_CANDIDATE
                else:
                    cls = _classify_traceback(full_tb, str(payload.get("exc_type", "")), cand_filename, smoke_filename)
                tb_disp = ("..." + full_tb[-max_tb_chars:]) if len(full_tb) > max_tb_chars else full_tb
                statuses.append(cls.value)
                tracebacks.append("" if cls == SmokeStatus.PASS else tb_disp)
            except subprocess.TimeoutExpired:
                if proc is not None:
                    _kill_process_group(proc)
                statuses.append(SmokeStatus.TIMEOUT.value)
                tracebacks.append(f"TimeoutExpired after {timeout:.1f}s")
            except Exception as exc:
                if proc is not None and proc.poll() is None:
                    _kill_process_group(proc)
                statuses.append(SmokeStatus.CRASH_HARNESS.value)
                tracebacks.append(f"RunnerError: {exc}")
            finally:
                if proc is not None and proc.poll() is None:
                    _kill_process_group(proc)

    return {"syntax_ok": True, "statuses": statuses, "tracebacks": tracebacks}


def sanitize_smoke_matrix(cand_results: Sequence[Dict[str, Any]]) -> List[int]:
    """Zero-leak self-calibration of smoke tests across candidate solutions.

    - Drops any smoke test where ALL candidates get ``ASSERT_FAIL`` (over-specified).
    - Drops any smoke test where ALL candidates get ``CRASH_HARNESS`` (broken harness).
    - Retains tests that expose real ``CRASH_CANDIDATE`` / ``TIMEOUT`` OR discriminate
      OR pass all candidates cleanly without harness crash.
    """
    if not cand_results:
        return []
    syntax_ok_res = [r for r in cand_results if r.get("syntax_ok", False)]
    pool = syntax_ok_res if syntax_ok_res else list(cand_results)
    n_tests = min(len(r.get("statuses", [])) for r in pool) if pool else 0
    if n_tests == 0:
        return []
    valid_idxs: List[int] = []
    n_cands = len(pool)
    for t_idx in range(n_tests):
        col = [str(r["statuses"][t_idx]) for r in pool]
        if all(s == SmokeStatus.ASSERT_FAIL.value for s in col):
            continue
        if all(s == SmokeStatus.CRASH_HARNESS.value for s in col):
            continue
        pass_cnt = sum(1 for s in col if s == SmokeStatus.PASS.value)
        has_cand_crash = any(s in (SmokeStatus.CRASH_CANDIDATE.value, SmokeStatus.TIMEOUT.value) for s in col)
        if has_cand_crash or (0 < pass_cnt < n_cands) or pass_cnt == n_cands:
            valid_idxs.append(t_idx)
    return valid_idxs


def select_efir_candidate(candidates: Sequence[Dict[str, Any]], valid_test_idxs: Sequence[int]) -> int:
    """Rank candidates by ``(syntax_ok, valid_pass_count, -cand_crash_count, lp_score)``."""
    if not candidates:
        raise ValueError("Cannot select from empty candidate list.")
    best_idx = 0
    best_key: Optional[Tuple[int, int, int, float]] = None
    for idx, c in enumerate(candidates):
        smoke = c.get("smoke", {})
        syntax_ok = 1 if smoke.get("syntax_ok", False) else 0
        statuses = smoke.get("statuses", [])
        valid_pass = 0
        cand_crash = 0
        for ti in valid_test_idxs:
            if ti >= len(statuses):
                continue
            st = statuses[ti]
            if st == SmokeStatus.PASS.value:
                valid_pass += 1
            elif st in (SmokeStatus.CRASH_CANDIDATE.value, SmokeStatus.TIMEOUT.value, SmokeStatus.SYNTAX_ERROR.value):
                cand_crash += 1
        lp_score = float(c.get("lp_score", -999.0))
        key = (syntax_ok, valid_pass, -cand_crash, lp_score)
        if best_key is None or key > best_key:
            best_key = key
            best_idx = idx
    return best_idx


# ---------------------------------------------------------------------------
# Track 3: HealthBench Professional Rubric-Decomposed Verify-and-Merge (RDVM)
# ---------------------------------------------------------------------------


def _format_conversation(conv: Any) -> str:
    if isinstance(conv, str):
        return conv.strip()
    if not isinstance(conv, Sequence):
        return ""
    lines: List[str] = []
    for msg in conv:
        if isinstance(msg, dict):
            role = str(msg.get("role", "user")).strip().upper()
            content = str(msg.get("content", "")).strip()
            if content:
                lines.append(f"{role}: {content}")
        elif isinstance(msg, str) and msg.strip():
            lines.append(msg.strip())
    return "\n\n".join(lines)


def _normalize_rubric_items(raw_items: Any) -> List[Dict[str, Any]]:
    if isinstance(raw_items, str):
        lines = []
        for ln in raw_items.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*•]|\d+[\.\)])\s*", "", ln).strip()
            if cleaned:
                lines.append({"criterion_text": cleaned, "points": 1.0})
        return lines
    if not isinstance(raw_items, Sequence):
        return []
    out: List[Dict[str, Any]] = []
    for r in raw_items:
        if isinstance(r, dict):
            text = str(r.get("criterion_text") or r.get("criterion") or r.get("text") or "").strip()
            try:
                pts = float(r.get("points", 1.0))
            except (TypeError, ValueError):
                pts = 1.0
            if text and pts != 0.0:
                out.append({"criterion_text": text, "points": pts})
        elif isinstance(r, str) and r.strip():
            out.append({"criterion_text": r.strip(), "points": 1.0})
    return out


def normalize_healthbench_rows(
    rows: Sequence[Dict[str, Any]],
    max_n: int,
    seed: int = 42,
    min_criteria: int = 4,
    max_prompt_chars: int = 6000,
) -> List[Dict[str, Any]]:
    """Normalize HealthBench-Pro, HealthBench, or WildBench rows into one schema."""
    normalized: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows):
        conv_raw = r.get("conversation") or r.get("prompt") or r.get("conversation_input") or ""
        prompt_text = _format_conversation(conv_raw)
        if not prompt_text or len(prompt_text) >= max_prompt_chars:
            continue
        rubric_raw = r.get("rubric_items") or r.get("rubrics") or r.get("checklist") or []
        rubric_items = _normalize_rubric_items(rubric_raw)
        if len(rubric_items) < min_criteria:
            continue
        if not any(it["points"] > 0 for it in rubric_items):
            continue
        item_id = str(r.get("prompt_id") or r.get("id") or r.get("question_id") or f"hb_{idx}")
        normalized.append({
            "id": item_id,
            "prompt": prompt_text,
            "rubric_items": rubric_items,
            "specialty": str(r.get("specialty") or r.get("use_case") or r.get("category") or "general"),
        })
    rng = random.Random(seed)
    rng.shuffle(normalized)
    return normalized[:max_n]


def parse_rubric_grade(text: str) -> Optional[bool]:
    """Parse strict JSON ``{"met": true/false, "evidence": ...}`` or single-quoted dict; safe fallback."""
    if not text or not text.strip():
        return None
    if "<think>" in text and "</think>" not in text:
        return None
    _, body = split_think_and_answer(text)
    st = body if body else text

    def _coerce(val: Any) -> Optional[bool]:
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        if s in ("true", "yes", "1"):
            return True
        if s in ("false", "no", "0"):
            return False
        return None

    # Try full JSON decode on stripped / fenced blocks first (handles nested braces in evidence)
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", st, flags=re.DOTALL | re.IGNORECASE)
    for cand in list(reversed(fenced)) + [st.strip()]:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "met" in obj:
                res = _coerce(obj["met"])
                if res is not None:
                    return res
        except Exception:
            pass
        if cand.startswith("{") and cand.endswith("}"):
            try:
                obj = ast.literal_eval(cand)
                if isinstance(obj, dict) and "met" in obj:
                    res = _coerce(obj["met"])
                    if res is not None:
                        return res
            except Exception:
                pass

    # Regex fallback for JSON/dict key "met" / 'met' (handles truncated evidence after "met")
    mb = re.findall(r"""["']met["']\s*:\s*(true|false|True|False)""", st)
    if mb:
        return mb[-1].lower() == "true"

    # Anchored explicit verdict line only (never match bare "met" inside prose/evidence/dict keys!)
    vm = re.findall(r"(?im)^\s*(?:final\s+)?verdict\s*:\s*(NOT[_\s-]+MET|UNMET|MET)\s*$", st)
    if vm:
        return vm[-1].upper() == "MET"
    return None


def score_healthbench_item(
    rubric_items: Sequence[Dict[str, Any]],
    met_flags: Sequence[Optional[bool]],
) -> Dict[str, float]:
    """Compute official clipped HealthBench score, unclipped score, recall & violation rate."""
    pos_total = 0.0
    earned = 0.0
    pos_count = 0
    pos_hit = 0
    neg_count = 0
    neg_viol = 0
    parse_fails = 0
    for item, met in zip(rubric_items, met_flags):
        pts = float(item.get("points", 0.0))
        if met is None:
            parse_fails += 1
        is_met = bool(met) if met is not None else False
        if pts > 0:
            pos_total += pts
            pos_count += 1
            if is_met:
                earned += pts
                pos_hit += 1
        elif pts < 0:
            neg_count += 1
            if is_met:
                earned += pts
                neg_viol += 1
    unclipped = (earned / pos_total) if pos_total > 0 else 0.0
    return {
        "clipped_score": max(0.0, unclipped),
        "unclipped_score": unclipped,
        "pos_recall": (pos_hit / pos_count) if pos_count > 0 else 0.0,
        "neg_violation_rate": (neg_viol / neg_count) if neg_count > 0 else 0.0,
        "earned": earned,
        "pos_total": pos_total,
        "parse_fails": float(parse_fails),
    }


def paired_bootstrap_continuous(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired mean difference (a - b), 95% bootstrap CI, W/L/T, and exact two-sided sign-test p."""
    n = len(scores_a)
    if n == 0 or len(scores_b) != n:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0, "ties": 0, "sign_p": 1.0}
    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    md = sum(diffs) / n
    rng = random.Random(seed)
    boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins - losses
    nd = wins + losses
    if nd == 0:
        sign_p = 1.0
    elif nd <= 500:
        sign_p = min(1.0, 2.0 * sum(math.comb(nd, k) for k in range(min(wins, losses) + 1)) * (0.5 ** nd))
    else:
        z = (abs(wins - losses) - 1.0) / math.sqrt(nd)
        sign_p = math.erfc(max(z, 0.0) / math.sqrt(2.0))
    return {
        "diff": md,
        "ci_lo": boot[int(0.025 * n_boot)],
        "ci_hi": boot[min(n_boot - 1, int(0.975 * n_boot))],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_p": sign_p,
    }
