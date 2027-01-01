"""Run 5B confirmatory evaluation utilities (Paper 1 Table 6 & Hypotheses H1-H4).

Implements every pre-registered baseline, control, and theorem validation routine
for the held-out unseen evaluation suite:
  - Fail-closed 13-gram + fuzzy token-Jaccard deduplication (`dedup_unseen_items`).
  - Early-stopping & weighting baselines on the same `k` paths:
      * Exact lazy `Majority-Lock` (`c1 - c2 > k - t`)
      * Adaptive Self-Consistency (`ASC`, Beta/Dirichlet posterior stopping)
      * Early-Stopping Self-Consistency (`ESC`, unanimous window stopping)
      * Logprob-weighted self-consistency
      * Zero-parameter `Adapt-C3 + Majority-Lock`
  - Diagnostic control: trace-length-alone within-question AUROC (`H2`).
  - Compute-matched active rival: split-gated extra SC `MV@(k+m)` (`H3`).
  - Locked zero-param strict swapped `Full-GenRM` `(2, 1)` + natural-vs-forced
    `Delta_FC` audit + full 4-cell `(p_j, p_j^(1), p_j^(2), rho, b, beta_logit, SNR)`
    + live plug-in Paper 1 Theorem 1 & Theorem 2 prediction check (`H1`).
  - Uniform 3-axis compute accounting (raw tokens, active TFLOPs, wall-clock s).
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from v5_genrm import (
        answers_equivalent_v5,
        is_close_split,
        rank_answer_clusters,
    )
except ImportError:  # pragma: no cover
    from src.v5_genrm import (
        answers_equivalent_v5,
        is_close_split,
        rank_answer_clusters,
    )


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value (normal approx when discordant > 500)."""
    nd = int(n10) + int(n01)
    if nd <= 0:
        return 1.0
    if nd <= 500:
        k_min = min(int(n10), int(n01))
        return min(1.0, 2.0 * sum(math.comb(nd, k) for k in range(k_min + 1)) * (0.5 ** nd))
    z = (abs(int(n10) - int(n01)) - 1.0) / math.sqrt(nd)
    return math.erfc(max(z, 0.0) / math.sqrt(2.0))


def paired_bootstrap_diff(
    acc_a: Sequence[int],
    acc_b: Sequence[int],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap CI + exact McNemar p-value for binary hit arrays ``acc_a - acc_b``."""
    n = len(acc_a)
    if n == 0 or len(acc_b) != n:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n10": 0, "n01": 0, "mcnemar_p": 1.0}
    diffs = [int(a) - int(b) for a, b in zip(acc_a, acc_b)]
    md = sum(diffs) / n
    rng = random.Random(seed)
    nb = max(1, int(n_boot))
    bm = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(nb))
    n10 = sum(1 for a, b in zip(acc_a, acc_b) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(acc_a, acc_b) if a == 0 and b == 1)
    return {
        "diff": md,
        "ci_lo": bm[int(0.025 * nb)],
        "ci_hi": bm[min(nb - 1, int(0.975 * nb))],
        "n10": n10,
        "n01": n01,
        "mcnemar_p": exact_mcnemar_p(n10, n01),
    }


_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm_words(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


def _word_ngrams(words: Sequence[str], n: int = 13) -> Set[Tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _token_jaccard(a: Set[str], b: Set[str], min_thresh: float = 0.0) -> float:
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    if min_thresh > 0.0:
        lo, hi = (la, lb) if la <= lb else (lb, la)
        if lo / float(hi) < min_thresh:
            return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(la + lb - inter)


def dedup_unseen_items(
    candidates: Sequence[Dict[str, Any]],
    blocklist_questions: Sequence[str],
    blocklist_ids: Optional[Set[str]] = None,
    ngram_n: int = 13,
    jaccard_thresh: float = 0.70,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fail-closed exact + 13-gram + fuzzy token-Jaccard deduplication.

    Excludes any candidate with empty question/gold, matching blocked ID,
    exact normalized text match, any shared ``ngram_n`` word n-gram, or
    token-Jaccard >= ``jaccard_thresh`` against the blocklist or previously
    retained items.
    """
    b_ids = set(blocklist_ids or ())
    b_norm: Set[str] = set()
    b_grams: Set[Tuple[str, ...]] = set()
    b_sets: List[Set[str]] = []

    for bq in blocklist_questions:
        ws = _norm_words(bq)
        if not ws:
            continue
        b_norm.add(" ".join(ws))
        b_grams.update(_word_ngrams(ws, ngram_n))
        b_sets.append(set(ws))

    kept: List[Dict[str, Any]] = []
    reasons: Counter[str] = Counter()

    for item in candidates:
        iid = str(item.get("id", "")).strip()
        q = str(item.get("question", "")).strip()
        gold = item.get("gold")
        if not q or gold is None or not str(gold).strip():
            reasons["empty_question_or_gold"] += 1
            continue
        if iid and iid in b_ids:
            reasons["blocked_id"] += 1
            continue
        ws = _norm_words(q)
        if not ws:
            reasons["empty_normalized"] += 1
            continue
        norm_s = " ".join(ws)
        if norm_s in b_norm:
            reasons["exact_match"] += 1
            continue
        ngs = _word_ngrams(ws, ngram_n)
        if ngs and (ngs & b_grams):
            reasons["ngram_overlap"] += 1
            continue
        wset = set(ws)
        if any(_token_jaccard(wset, bs, min_thresh=jaccard_thresh) >= jaccard_thresh for bs in b_sets):
            reasons["jaccard_overlap"] += 1
            continue
        # Passed all fail-closed checks; add to self-dedup pool too
        kept.append(item)
        b_norm.add(norm_s)
        b_grams.update(ngs)
        b_sets.append(wset)
        if iid:
            b_ids.add(iid)

    report = {
        "input_count": len(candidates),
        "retained_count": len(kept),
        "excluded_count": len(candidates) - len(kept),
        "excluded_by_reason": dict(reasons),
        "ngram_n": ngram_n,
        "jaccard_thresh": jaccard_thresh,
    }
    return kept, report


def compute_3axis_cost(
    raw_tokens: float,
    active_params_b: float,
    wall_seconds: float,
) -> Dict[str, float]:
    """Uniform 3-axis compute accounting (Paper 1 Table 6).

    Approximates active-parameter forward FLOPs as ``2 * P_active * tokens``
    (in TFLOPs = 1e12 FLOPs, where ``active_params_b`` is billions of active
    parameters per forward token).
    """
    tok = float(max(0.0, raw_tokens))
    tflops = 2.0 * float(active_params_b) * tok / 1e3
    return {
        "raw_tokens": tok,
        "active_tflops": tflops,
        "wall_seconds": float(max(0.0, wall_seconds)),
    }


def _path_tokens(p: Dict[str, Any]) -> float:
    return float(p.get("n_tokens", p.get("raw_tokens", 0)) or 0.0) + float(p.get("prompt_tokens", 0) or 0.0)


def _path_wall_seq_sim(p: Dict[str, Any], rec: Dict[str, Any], k: int) -> float:
    """Estimated sequential wall time for a single path (linear share of stage0/stage1 batch wall if absent)."""
    if p.get("wall_seconds") is not None:
        return float(p["wall_seconds"])
    batch_wall = rec.get("stage0_wall_seconds")
    if batch_wall is None:
        batch_wall = rec.get("stage1_wall_seconds", 0.0)
    return float(batch_wall or 0.0) / max(1, k)


def _log_beta_cdf_approx(p_thresh: float, a_alpha: float, b_beta: float, draws: int = 0) -> float:
    """Exact regularized incomplete beta complement ``P(p > p_thresh)`` via numerical integration.

    Uses Simpson's rule on [p_thresh, 1] when ``a_alpha, b_beta`` are modest integer
    vote counts (fast, deterministic, zero scipy dependency).
    """
    if a_alpha <= 0:
        return 0.0
    if b_beta <= 0:
        return 1.0
    # Compute log Beta(a, b) via lgamma
    log_b = math.lgamma(a_alpha) + math.lgamma(b_beta) - math.lgamma(a_alpha + b_beta)
    n_steps = 64  # even for Simpson's rule
    lo = max(1e-9, min(1.0 - 1e-9, p_thresh))
    hi = 1.0 - 1e-9
    h = (hi - lo) / n_steps

    def _pdf(x: float) -> float:
        lx = (a_alpha - 1.0) * math.log(x) + (b_beta - 1.0) * math.log(1.0 - x) - log_b
        return math.exp(max(-700.0, min(50.0, lx)))

    total = _pdf(lo) + _pdf(hi)
    for i in range(1, n_steps):
        w = 4.0 if i % 2 == 1 else 2.0
        total += w * _pdf(lo + i * h)
    val = total * (h / 3.0)
    return max(0.0, min(1.0, val))


def _summarize_stopping_rule(
    records: Sequence[Dict[str, Any]],
    k: int,
    active_params_b: float,
    stop_fn: Callable[[Sequence[Dict[str, Any]], str, int], Tuple[int, Optional[str]]],
    mv_hits: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    hits: List[int] = []
    tot_tok = 0.0
    tot_wall = 0.0
    tot_paths = 0
    for rec in records:
        paths = list(rec.get("paths", []))[:k]
        tt = rec.get("task_type", "mc")
        if not paths:
            hits.append(0)
            continue
        t_stop, pred = stop_fn(paths, tt, len(paths))
        t_stop = max(1, min(len(paths), int(t_stop)))
        hit = int(answers_equivalent_v5(pred, rec.get("gold"), tt)) if pred is not None else 0
        hits.append(hit)
        tot_paths += t_stop
        tot_tok += sum(_path_tokens(p) for p in paths[:t_stop])
        tot_wall += sum(_path_wall_seq_sim(p, rec, len(paths)) for p in paths[:t_stop])
    n = max(1, len(records))
    avg_tok = tot_tok / n
    avg_wall = tot_wall / n
    cost = compute_3axis_cost(avg_tok, active_params_b, avg_wall)
    out: Dict[str, Any] = {
        "n": len(records),
        "acc": sum(hits) / n,
        "avg_paths": tot_paths / n,
        "avg_tokens": avg_tok,
        "wall_seq_sim_s": avg_wall,
        **cost,
        "hits": hits,
    }
    if mv_hits is not None and len(mv_hits) == len(hits):
        out["ci_vs_mv"] = paired_bootstrap_diff(hits, mv_hits, n_boot=2000, seed=42)
    return out


def simulate_mv_k(
    records: Sequence[Dict[str, Any]],
    k: int,
    active_params_b: float = 3.0,
) -> Dict[str, Any]:
    def _fn(paths: Sequence[Dict[str, Any]], tt: str, kk: int) -> Tuple[int, Optional[str]]:
        cls = rank_answer_clusters(paths[:kk], tt, max_chars=256)
        return kk, (cls[0].answer if cls else None)

    return _summarize_stopping_rule(records, k, active_params_b, _fn)


def simulate_majority_lock(
    records: Sequence[Dict[str, Any]],
    k: int,
    active_params_b: float = 3.0,
    mv_hits: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Exact lossless lazy stopping: halt as soon as ``c1 - c2 > k - t``."""

    def _fn(paths: Sequence[Dict[str, Any]], tt: str, kk: int) -> Tuple[int, Optional[str]]:
        for t in range(1, kk + 1):
            cls = rank_answer_clusters(paths[:t], tt, max_chars=256)
            if not cls:
                continue
            c1 = cls[0].votes
            c2 = cls[1].votes if len(cls) > 1 else 0
            if c1 - c2 > (kk - t):
                return t, cls[0].answer
        cls = rank_answer_clusters(paths[:kk], tt, max_chars=256)
        return kk, (cls[0].answer if cls else None)

    return _summarize_stopping_rule(records, k, active_params_b, _fn, mv_hits=mv_hits)


def simulate_asc(
    records: Sequence[Dict[str, Any]],
    k: int,
    beta_thresh: float = 0.95,
    min_t: int = 2,
    active_params_b: float = 3.0,
    mv_hits: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Adaptive Self-Consistency (Aggarwal et al., EMNLP 2023): stop when ``P(p_1 > 0.5 | c_1, c_2) >= beta_thresh``."""

    def _fn(paths: Sequence[Dict[str, Any]], tt: str, kk: int) -> Tuple[int, Optional[str]]:
        for t in range(max(1, min_t), kk + 1):
            cls = rank_answer_clusters(paths[:t], tt, max_chars=256)
            if not cls:
                continue
            c1 = cls[0].votes
            c2 = cls[1].votes if len(cls) > 1 else 0
            if c1 > c2 and _log_beta_cdf_approx(0.5, c1 + 1.0, c2 + 1.0) >= beta_thresh:
                return t, cls[0].answer
        cls = rank_answer_clusters(paths[:kk], tt, max_chars=256)
        return kk, (cls[0].answer if cls else None)

    res = _summarize_stopping_rule(records, k, active_params_b, _fn, mv_hits=mv_hits)
    res["beta_thresh"] = beta_thresh
    return res


def simulate_esc(
    records: Sequence[Dict[str, Any]],
    k: int,
    window: int = 2,
    active_params_b: float = 3.0,
    mv_hits: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Early-Stopping Self-Consistency (Li et al., ICLR 2024): stop on first unanimous window."""
    w = max(2, int(window))

    def _fn(paths: Sequence[Dict[str, Any]], tt: str, kk: int) -> Tuple[int, Optional[str]]:
        for t in range(w, kk + 1, w):
            win = paths[t - w : t]
            cls_w = rank_answer_clusters(win, tt, max_chars=256)
            if len(cls_w) == 1 and cls_w[0].votes == w:
                return t, cls_w[0].answer
        cls = rank_answer_clusters(paths[:kk], tt, max_chars=256)
        return kk, (cls[0].answer if cls else None)

    res = _summarize_stopping_rule(records, k, active_params_b, _fn, mv_hits=mv_hits)
    res["window"] = w
    return res


def simulate_adapt_c3_lock(
    records: Sequence[Dict[str, Any]],
    k: int,
    active_params_b: float = 3.0,
    mv_hits: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Zero-parameter Adapt-C3 (`c1 >= 3` & `c1 - c2 >= 2`) + lossless Majority-Lock.

    Note: Generalized from Run 5A's stricter `m in (3, 4)` unanimous-only check +
    `top_v > k / 2` lock; stops whenever the leader has >= 3 votes with >= 2 lead
    OR can no longer be caught by the remaining ``k - t`` paths.
    """

    def _fn(paths: Sequence[Dict[str, Any]], tt: str, kk: int) -> Tuple[int, Optional[str]]:
        for t in range(1, kk + 1):
            cls = rank_answer_clusters(paths[:t], tt, max_chars=256)
            if not cls:
                continue
            c1 = cls[0].votes
            c2 = cls[1].votes if len(cls) > 1 else 0
            if (c1 >= 3 and c1 - c2 >= 2) or (c1 - c2 > (kk - t)):
                return t, cls[0].answer
        cls = rank_answer_clusters(paths[:kk], tt, max_chars=256)
        return kk, (cls[0].answer if cls else None)

    return _summarize_stopping_rule(records, k, active_params_b, _fn, mv_hits=mv_hits)


def simulate_logprob_weighted_sc(
    records: Sequence[Dict[str, Any]],
    k: int,
    active_params_b: float = 3.0,
    temp: float = 1.0,
    mv_hits: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Full-budget self-consistency weighted by softmax-normalized path log-prob score (mean + 0.5*p10)."""
    hits: List[int] = []
    tot_tok = 0.0
    tot_wall = 0.0
    tot_paths = 0
    for rec in records:
        paths = list(rec.get("paths", []))[:k]
        tt = rec.get("task_type", "mc")
        if not paths:
            hits.append(0)
            continue
        tot_paths += len(paths)
        tot_tok += sum(_path_tokens(p) for p in paths)
        tot_wall += sum(_path_wall_seq_sim(p, rec, len(paths)) for p in paths)
        scores = []
        for p in paths:
            feats = p.get("lp_feats")
            if isinstance(feats, Sequence) and len(feats) >= 3:
                raw_s = float(feats[0]) + 0.5 * float(feats[2])
                scores.append(raw_s / max(1e-3, temp))
            elif isinstance(feats, Sequence) and len(feats) >= 1:
                scores.append(float(feats[0]) / max(1e-3, temp))
            else:
                scores.append(0.0)
        mx = max(scores)
        weights = [math.exp(max(-50.0, s - mx)) for s in scores]
        clusters: List[Tuple[str, float]] = []
        for p, w in zip(paths, weights):
            ans = p.get("answer")
            if ans is None or not str(ans).strip():
                continue
            placed = False
            for ci, (ca, cw) in enumerate(clusters):
                if answers_equivalent_v5(ans, ca, tt):
                    clusters[ci] = (ca, cw + w)
                    placed = True
                    break
            if not placed:
                clusters.append((str(ans), w))
        pred = max(clusters, key=lambda x: x[1])[0] if clusters else None
        hits.append(int(answers_equivalent_v5(pred, rec.get("gold"), tt)) if pred is not None else 0)
    n = max(1, len(records))
    avg_wall = tot_wall / n
    cost = compute_3axis_cost(tot_tok / n, active_params_b, avg_wall)
    out: Dict[str, Any] = {
        "n": len(records),
        "acc": sum(hits) / n,
        "avg_paths": tot_paths / n,
        "avg_tokens": tot_tok / n,
        "wall_seq_sim_s": avg_wall,
        **cost,
        "hits": hits,
    }
    if mv_hits is not None and len(mv_hits) == len(hits):
        out["ci_vs_mv"] = paired_bootstrap_diff(hits, mv_hits, n_boot=2000, seed=42)
    return out


def _single_q_auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def compute_trace_length_within_auroc(
    records: Sequence[Dict[str, Any]],
    k: int = 8,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Within-question AUROC of ``-raw_tokens`` (shorter trace = higher score) + pooled AUROC."""
    q_aurocs: List[float] = []
    all_y: List[int] = []
    all_s: List[float] = []
    for rec in records:
        paths = list(rec.get("paths", []))[:k]
        ys = [int(bool(p.get("correct", 0))) for p in paths]
        ss = [-float(p.get("raw_tokens", p.get("n_tokens", 0)) or 0.0) for p in paths]
        all_y.extend(ys)
        all_s.extend(ss)
        qa = _single_q_auroc(ys, ss)
        if qa is not None:
            q_aurocs.append(qa)
    pooled = _single_q_auroc(all_y, all_s)
    within = (sum(q_aurocs) / len(q_aurocs)) if q_aurocs else None
    ci_lo = ci_hi = None
    if q_aurocs:
        rng = random.Random(seed)
        boots = sorted(
            sum(q_aurocs[rng.randrange(len(q_aurocs))] for _ in range(len(q_aurocs))) / len(q_aurocs)
            for _ in range(n_boot)
        )
        ci_lo = boots[int(0.025 * len(boots))]
        ci_hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return {
        "n_questions": len(records),
        "n_mixed": len(q_aurocs),
        "pooled_auroc": pooled,
        "within_q_auroc": within,
        "within_q_ci_lo": ci_lo,
        "within_q_ci_hi": ci_hi,
    }


def compute_split_gated_extra_sc(
    base_records: Sequence[Dict[str, Any]],
    extra_by_id: Dict[str, Dict[str, Any]],
    k: int = 8,
    close_margin: int = 2,
    extra_ms: Sequence[int] = (1, 2, 3, 4),
    active_params_b: float = 3.0,
) -> Dict[str, Any]:
    """Evaluate split-gated extra SC ``MV@(k+m)`` triggered strictly on close splits."""
    base_mv = simulate_mv_k(base_records, k, active_params_b=active_params_b)
    mv_hits = base_mv["hits"]
    close_ids: Set[str] = set()
    for rec in base_records:
        cls = rank_answer_clusters(list(rec.get("paths", []))[:k], rec.get("task_type", "mc"), max_chars=256)
        if is_close_split(cls, max_margin=close_margin):
            close_ids.add(str(rec["id"]))

    results: Dict[str, Any] = {
        "base_k": k,
        "close_n": len(close_ids),
        "by_m": {},
    }
    for m in extra_ms:
        hits: List[int] = []
        close_hits: List[int] = []
        close_mv_hits: List[int] = []
        close_hits_by_id: Dict[str, int] = {}
        tot_tok = 0.0
        tot_wall = 0.0
        for rec, mvh in zip(base_records, mv_hits):
            iid = str(rec["id"])
            tt = rec.get("task_type", "mc")
            base_paths = list(rec.get("paths", []))[:k]
            tot_tok += sum(_path_tokens(p) for p in base_paths)
            tot_wall += sum(_path_wall_seq_sim(p, rec, len(base_paths)) for p in base_paths)
            comb = list(base_paths)
            if iid in close_ids and iid in extra_by_id:
                ex_rec = extra_by_id[iid]
                ex_paths = list(ex_rec.get("extra_paths", []))[:m]
                comb.extend(ex_paths)
                tot_tok += sum(_path_tokens(p) for p in ex_paths)
                tot_wall += sum(_path_wall_seq_sim(p, ex_rec, max(1, len(ex_rec.get("extra_paths", [])))) for p in ex_paths)
            cls = rank_answer_clusters(comb, tt, max_chars=256)
            pred = cls[0].answer if cls else None
            hit = int(answers_equivalent_v5(pred, rec.get("gold"), tt)) if pred is not None else 0
            hits.append(hit)
            if iid in close_ids:
                close_hits.append(hit)
                close_mv_hits.append(mvh)
                close_hits_by_id[iid] = hit
        n = max(1, len(base_records))
        cn = max(1, len(close_hits))
        avg_wall = tot_wall / n
        cost = compute_3axis_cost(tot_tok / n, active_params_b, avg_wall)
        results["by_m"][str(m)] = {
            "m": int(m),
            "acc": sum(hits) / n,
            "close_acc": sum(close_hits) / cn,
            "extra_tok_pct": 100.0 * (cost["raw_tokens"] - base_mv["raw_tokens"]) / max(1e-9, base_mv["raw_tokens"]),
            "wall_seq_sim_s": avg_wall,
            **cost,
            "ci_vs_mv": paired_bootstrap_diff(hits, mv_hits, n_boot=2000, seed=42),
            "close_ci_vs_mv": paired_bootstrap_diff(close_hits, close_mv_hits, n_boot=2000, seed=42) if close_hits else None,
            "hits": hits,
            "close_hits": close_hits,
            "close_hits_by_id": close_hits_by_id,
        }
    return results


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def evaluate_strict_swapped_genrm(
    base_records: Sequence[Dict[str, Any]],
    genrm_rows: Sequence[Dict[str, Any]],
    k: int = 8,
    extra_sc_summary: Optional[Dict[str, Any]] = None,
    active_params_b: float = 3.0,
    close_margin: int = 2,
    judge_active_params_b: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate locked zero-param strict swapped ``Full-GenRM`` `(2, 1)` + Paper 1 Theorems 1 & 2."""
    by_id = {str(r["id"]): r for r in genrm_rows}
    j_params_b = float(active_params_b if judge_active_params_b is None else judge_active_params_b)
    base_mv = simulate_mv_k(base_records, k, active_params_b=active_params_b)
    mv_hits = base_mv["hits"]

    full_hits: List[int] = []
    nat_hits: List[int] = []  # strictly non-forced verdicts only (Delta_FC)
    cont_hits: List[int] = []  # continuous S = 0.5*(L12+L21) > 0 rule
    close_mv_hits: List[int] = []
    close_genrm_hits: List[int] = []
    close_nat_hits: List[int] = []
    close_genrm_by_id: Dict[str, int] = {}
    forced_pair_genrm_hits: List[int] = []
    forced_pair_nat_hits: List[int] = []

    # Combined Adapt-C3+Lock + Gated Full-GenRM (H11)
    comb_hits: List[int] = []
    comb_tok_tot = 0.0
    comb_gen_tok_tot = 0.0
    comb_judge_tok_tot = 0.0
    comb_wall_tot = 0.0
    comb_genrm_invoked = 0

    y1_pairs: Counter[str] = Counter()
    y2_pairs: Counter[str] = Counter()
    neither_pairs: Counter[str] = Counter()
    y1_n = y2_n = neither_n = 0
    trunc_calls = 0
    forced_calls = 0
    total_calls = 0
    valid_pairs = 0
    natural_pairs = 0

    tot_tok = 0.0
    tot_gen_tok = 0.0
    tot_judge_tok = 0.0
    tot_decode_only_tok = 0.0
    tot_wall = 0.0
    genrm_tok_sum = 0.0
    genrm_cnt = 0

    # For Pearson rho_{12,21} and position bias (note: v12, v21 in {1,2} are SLOT indices: 1=Slot A, 2=Slot B)
    z12_corr: List[float] = []
    z21_corr: List[float] = []
    slot_a_votes = 0
    slot_votes_total = 0
    slot_a_votes_mixed = 0
    slot_votes_mixed = 0
    duplicate_equiv_pairs = 0
    beta_diffs: List[float] = []
    s_y1: List[float] = []
    s_y2: List[float] = []

    for rec, mvh in zip(base_records, mv_hits):
        iid = str(rec["id"])
        tt = rec.get("task_type", "mc")
        gold = rec.get("gold")
        base_paths = list(rec.get("paths", []))[:k]
        s0_item_tok = sum(_path_tokens(p) for p in base_paths)
        s0_item_dec = sum(float(p.get("n_tokens", p.get("raw_tokens", 0)) or 0.0) for p in base_paths)
        tot_tok += s0_item_tok
        tot_gen_tok += s0_item_tok
        tot_decode_only_tok += s0_item_dec
        tot_wall += sum(_path_wall_seq_sim(p, rec, len(base_paths)) for p in base_paths)

        # Adapt-C3+Lock prefix stop for combined rule
        kk = len(base_paths)
        c3_t = kk
        c3_cls: List[Any] = []
        for t in range(1, kk + 1):
            cls_t = rank_answer_clusters(base_paths[:t], tt, max_chars=256)
            if not cls_t:
                continue
            c1_t = cls_t[0].votes
            c2_t = cls_t[1].votes if len(cls_t) > 1 else 0
            if (c1_t >= 3 and c1_t - c2_t >= 2) or (c1_t - c2_t > (kk - t)):
                c3_t = t
                c3_cls = cls_t
                break
        if not c3_cls and kk > 0:
            c3_cls = rank_answer_clusters(base_paths[:kk], tt, max_chars=256)
        c3_pred = c3_cls[0].answer if c3_cls else None
        c3_gen_tok = sum(_path_tokens(p) for p in base_paths[:c3_t])
        comb_tok_tot += c3_gen_tok
        comb_gen_tok_tot += c3_gen_tok
        comb_wall_tot += sum(_path_wall_seq_sim(p, rec, max(1, kk)) for p in base_paths[:c3_t])
        c3_is_close_full = (c3_t == kk) and is_close_split(c3_cls, max_margin=close_margin)

        g = by_id.get(iid)
        if g is None:
            full_hits.append(mvh)
            nat_hits.append(mvh)
            cont_hits.append(mvh)
            comb_hits.append(int(answers_equivalent_v5(c3_pred, gold, tt)) if c3_pred is not None else 0)
            continue

        genrm_cnt += 1
        g_dec_tok = float(g.get("tokens_genrm", 0) or 0.0)
        g_tok = g_dec_tok + float(g.get("prompt_tokens_genrm", 0) or 0.0)
        g_wall = float(g.get("wall_seconds", 0.0) or 0.0)
        genrm_tok_sum += g_tok
        tot_tok += g_tok
        tot_judge_tok += g_tok
        tot_decode_only_tok += g_dec_tok
        tot_wall += g_wall

        v12 = g.get("v12")
        v21 = g.get("v21")
        f12 = bool(g.get("forced_12", False))
        f21 = bool(g.get("forced_21", False))
        tr12 = bool(g.get("trunc_12", False))
        tr21 = bool(g.get("trunc_21", False))
        forced_calls += int(f12) + int(f21)
        trunc_calls += int(tr12) + int(tr21)
        total_calls += 2
        if v12 in (1, 2) and v21 in (1, 2):
            valid_pairs += 1
        if not f12 and not f21 and v12 in (1, 2) and v21 in (1, 2):
            natural_pairs += 1

        # Strict swapped (2, 1) overturn rule (never overturn on swap splits)
        mv_ans = g.get("mv_ans")
        ru_ans = g.get("runner_up")
        overturn = (v12 == 2 and v21 == 1)
        pred = ru_ans if overturn else mv_ans
        gh = int(answers_equivalent_v5(pred, gold, tt)) if pred is not None else 0

        # Combined Adapt-C3+Lock + Gated Full-GenRM (invokes GenRM only if C3 reached k and remained close)
        if c3_is_close_full:
            comb_genrm_invoked += 1
            comb_tok_tot += g_tok
            comb_judge_tok_tot += g_tok
            comb_wall_tot += g_wall
            comb_hits.append(gh)
        else:
            comb_hits.append(int(answers_equivalent_v5(c3_pred, gold, tt)) if c3_pred is not None else 0)

        # Natural-only rule (Delta_FC): only allow overturn when BOTH calls ended naturally
        nat_overturn = overturn and (not f12 and not f21)
        nat_pred = ru_ans if nat_overturn else mv_ans
        nh = int(answers_equivalent_v5(nat_pred, gold, tt)) if nat_pred is not None else 0
        if f12 or f21:
            forced_pair_genrm_hits.append(gh)
            forced_pair_nat_hits.append(nh)

        # Continuous top-20 logprob swap-canceled rule (Corollary 1)
        l12 = g.get("logodds_12_ru")
        l21 = g.get("logodds_21_ru")
        has_lo = l12 is not None and l21 is not None
        if has_lo:
            s_val = 0.5 * (float(l12) + float(l21))
            # Note: logodds_*_ru is positive favoring runner_up (a2); beta favors slot A
            # In order (a1, a2), slot A is a1 (so favors runner_up negative); in (a2, a1), slot A is a2 (positive)
            beta_diffs.append(0.5 * (float(l21) - float(l12)))
            cont_pred = ru_ans if s_val > 0.0 else mv_ans
            ch = int(answers_equivalent_v5(cont_pred, gold, tt)) if cont_pred is not None else 0
        else:
            s_val = None
            ch = gh

        full_hits.append(gh)
        nat_hits.append(nh)
        cont_hits.append(ch)
        close_mv_hits.append(mvh)
        close_genrm_hits.append(gh)
        close_nat_hits.append(nh)
        close_genrm_by_id[iid] = gh

        # 4-cell classification on ground truth (excluding duplicate-cluster pairs where mv_ans == runner_up)
        same_top2 = bool(answers_equivalent_v5(mv_ans, ru_ans, tt))
        if same_top2:
            duplicate_equiv_pairs += 1
        ok1 = bool(answers_equivalent_v5(mv_ans, gold, tt))
        ok2 = bool(answers_equivalent_v5(ru_ans, gold, tt))
        if v12 in (1, 2):
            slot_a_votes += int(v12 == 1)
            slot_votes_total += 1
        if v21 in (1, 2):
            slot_a_votes += int(v21 == 1)
            slot_votes_total += 1

        if not same_top2 and ok1 and not ok2:
            y1_n += 1
            y1_pairs[str((v12, v21))] += 1
            if v12 in (1, 2) and v21 in (1, 2):
                z12_corr.append(1.0 if v12 == 1 else 0.0)
                z21_corr.append(1.0 if v21 == 2 else 0.0)
                slot_a_votes_mixed += int(v12 == 1) + int(v21 == 1)
                slot_votes_mixed += 2
            if s_val is not None:
                s_y1.append(s_val)
        elif not same_top2 and ok2 and not ok1:
            y2_n += 1
            y2_pairs[str((v12, v21))] += 1
            if v12 in (1, 2) and v21 in (1, 2):
                z12_corr.append(1.0 if v12 == 2 else 0.0)
                z21_corr.append(1.0 if v21 == 1 else 0.0)
                slot_a_votes_mixed += int(v12 == 1) + int(v21 == 1)
                slot_votes_mixed += 2
            if s_val is not None:
                s_y2.append(s_val)
        else:
            neither_n += 1
            neither_pairs[str((v12, v21))] += 1

    # Class-conditional accuracy (sycophancy audit)
    def _class_acc(counter: Counter[str], y_count: int, target_y: int) -> Optional[float]:
        if y_count == 0:
            return None
        good = 0
        denom = 0
        for pstr, c in counter.items():
            # pstr is e.g. "(1, 2)"
            m = re.match(r"^\((\d|None),\s*(\d|None)\)$", pstr)
            if not m:
                continue
            a_s, b_s = m.group(1), m.group(2)
            if a_s in ("1", "2"):
                good += c * int((int(a_s) == 1) if target_y == 1 else (int(a_s) == 2))
                denom += c
            if b_s in ("1", "2"):
                good += c * int((int(b_s) == 2) if target_y == 1 else (int(b_s) == 1))
                denom += c
        return (good / denom) if denom > 0 else None

    pj1 = _class_acc(y1_pairs, y1_n, 1)
    pj2 = _class_acc(y2_pairs, y2_n, 2)
    n_top2 = y1_n + y2_n
    if n_top2 > 0 and z12_corr:
        pj = 0.5 * (sum(z12_corr) + sum(z21_corr)) / len(z12_corr)
    else:
        pj = None
    rho = _pearson_corr(z12_corr, z21_corr)
    b_prob = ((slot_a_votes / slot_votes_total) - 0.5) if slot_votes_total > 0 else 0.0
    b_mixed = ((slot_a_votes_mixed / slot_votes_mixed) - 0.5) if slot_votes_mixed > 0 else b_prob
    beta_logit = (sum(beta_diffs) / len(beta_diffs)) if beta_diffs else None

    # Continuous Corollary 1 SNR (signed; sigma pooled across Y=1 and Y=2)
    snr_swap = None
    if len(s_y1) >= 2 and len(s_y2) >= 2:
        m1 = sum(s_y1) / len(s_y1)
        m2 = sum(s_y2) / len(s_y2)
        v1 = sum((x - m1) ** 2 for x in s_y1) / max(1, len(s_y1) - 1)
        v2 = sum((x - m2) ** 2 for x in s_y2) / max(1, len(s_y2) - 1)
        sp = math.sqrt(0.5 * (v1 + v2))
        if sp > 1e-9:
            snr_swap = (m2 - m1) / (2.0 * sp)

    # Paper 1 Theorem 1 plug-in prediction (only emit when rho is empirically defined)
    s_top2 = (n_top2 / genrm_cnt) if genrm_cnt > 0 else 0.0
    pi_top2 = (y1_n / n_top2) if n_top2 > 0 else 0.5
    thm1: Dict[str, Any] = {"s_top2": s_top2, "pi_top2": pi_top2}
    if pj is not None and 0.5 <= pj < 1.0 and abs(b_mixed) < min(pj, 1.0 - pj):
        thm1.update({"p_j": pj, "rho": rho, "b": b_mixed})
        if rho is not None:
            V = math.sqrt((pj ** 2 - b_mixed ** 2) * ((1.0 - pj) ** 2 - b_mixed ** 2))
            p_agree = 1.0 - 2.0 * pj * (1.0 - pj) - 2.0 * (b_mixed ** 2) + 2.0 * rho * V
            pred_delta_mv = (pj - 0.5) - (pi_top2 - 0.5) * p_agree
            rho_star = (
                (pj * (1.0 - pj) + b_mixed ** 2 - (pi_top2 - pj) / (2.0 * pi_top2 - 1.0)) / V
                if pi_top2 > 0.5 and V > 1e-9
                else None
            )
            thm1.update({
                "p_agree": p_agree,
                "rho_star": rho_star,
                "pred_close_gain_pp": 100.0 * s_top2 * pred_delta_mv,
            })

    # Compute-matched m & comparison vs split-gated extra SC (H3)
    avg_path_tok = base_mv["raw_tokens"] / max(1, k)
    avg_genrm_tok = (genrm_tok_sum / max(1, genrm_cnt)) if genrm_cnt > 0 else 0.0
    m_equiv = (avg_genrm_tok * (j_params_b / max(1e-9, active_params_b)) / avg_path_tok) if avg_path_tok > 0 else 0.0

    n = max(1, len(base_records))
    avg_wall = tot_wall / n
    cost = compute_3axis_cost(tot_tok / n, active_params_b, avg_wall)
    cost["active_tflops"] = 2.0 * (float(active_params_b) * (tot_gen_tok / n) + j_params_b * (tot_judge_tok / n)) / 1e3
    cost["decode_only_tokens"] = tot_decode_only_tok / n
    comb_wall_avg = comb_wall_tot / n
    comb_cost = compute_3axis_cost(comb_tok_tot / n, active_params_b, comb_wall_avg)
    comb_cost["active_tflops"] = (
        2.0 * (float(active_params_b) * (comb_gen_tok_tot / n) + j_params_b * (comb_judge_tok_tot / n)) / 1e3
    )
    combined_adapt_c3_genrm = {
        "acc": sum(comb_hits) / n,
        "genrm_invoked_n": comb_genrm_invoked,
        "extra_tok_pct_vs_mv": 100.0 * (comb_cost["raw_tokens"] - base_mv["raw_tokens"]) / max(1e-9, base_mv["raw_tokens"]),
        "extra_tflops_pct_vs_mv": 100.0 * (comb_cost["active_tflops"] - base_mv["active_tflops"]) / max(1e-9, base_mv["active_tflops"]),
        "wall_seq_sim_s": comb_wall_avg,
        **comb_cost,
        "ci_vs_mv": paired_bootstrap_diff(comb_hits, mv_hits, n_boot=2000, seed=42),
    }

    matched_sc = None
    ex_m2_acc: Optional[float] = None
    ex_m4_acc: Optional[float] = None
    if extra_sc_summary and extra_sc_summary.get("by_m"):
        by_m_ex = extra_sc_summary["by_m"]
        if "2" in by_m_ex:
            ex_m2_acc = float(by_m_ex["2"]["acc"])
        if "4" in by_m_ex:
            ex_m4_acc = float(by_m_ex["4"]["acc"])
        best_m_key = min(
            by_m_ex.keys(),
            key=lambda mk: abs(float(by_m_ex[mk]["active_tflops"]) - float(cost["active_tflops"])),
        )
        ms = by_m_ex[best_m_key]
        ms_close_by_id = ms.get("close_hits_by_id") or {}
        common_close_ids = sorted(set(close_genrm_by_id.keys()) & set(ms_close_by_id.keys()))
        if common_close_ids:
            close_ci_matched = paired_bootstrap_diff(
                [close_genrm_by_id[i] for i in common_close_ids],
                [ms_close_by_id[i] for i in common_close_ids],
                n_boot=2000,
                seed=42,
            )
        elif close_genrm_hits and not ms_close_by_id and len(close_genrm_hits) == len(ms["close_hits"]):
            close_ci_matched = paired_bootstrap_diff(close_genrm_hits, ms["close_hits"], n_boot=2000, seed=42)
        else:
            close_ci_matched = None
        matched_sc = {
            "m": ms["m"],
            "acc": ms["acc"],
            "close_acc": ms["close_acc"],
            "raw_tokens": ms["raw_tokens"],
            "active_tflops": ms["active_tflops"],
            "wall_seconds": ms["wall_seconds"],
            "wall_seq_sim_s": ms.get("wall_seq_sim_s", ms["wall_seconds"]),
            "common_close_n": len(common_close_ids),
            "ci_genrm_vs_matched_sc": paired_bootstrap_diff(full_hits, ms["hits"], n_boot=2000, seed=42),
            "close_ci_genrm_vs_matched_sc": close_ci_matched,
        }

    wins = y2_pairs.get(str((2, 1)), 0)
    losses = y1_pairs.get(str((2, 1)), 0)
    cn = max(1, len(close_mv_hits))
    obs_close_gain_pp = 100.0 * (sum(close_genrm_hits) - sum(close_mv_hits)) / cn
    delta_fc_pp = 100.0 * (sum(close_genrm_hits) - sum(close_nat_hits)) / cn
    delta_fc_on_forced_pp = (
        100.0 * (sum(forced_pair_genrm_hits) - sum(forced_pair_nat_hits)) / len(forced_pair_genrm_hits)
        if forced_pair_genrm_hits
        else None
    )

    return {
        "n": len(base_records),
        "n_total": len(base_records),
        "n_close": genrm_cnt,
        "mv_acc": base_mv["acc"],
        "extra_sc_m2_acc": ex_m2_acc,
        "extra_sc_m4_acc": ex_m4_acc,
        "judge_active_params_b": j_params_b,
        "acc": sum(full_hits) / n,
        "acc_natural_only": sum(nat_hits) / n,
        "acc_continuous_logodds": sum(cont_hits) / n,
        "close_mv_acc": sum(close_mv_hits) / cn,
        "close_genrm_acc": sum(close_genrm_hits) / cn,
        "close_natural_acc": sum(close_nat_hits) / cn,
        "delta_fc_pp": delta_fc_pp,
        "delta_fc_on_forced_pp": delta_fc_on_forced_pp,
        "n_forced_pairs": len(forced_pair_genrm_hits),
        "obs_close_gain_pp": obs_close_gain_pp,
        "strict_21_wins": wins,
        "strict_21_losses": losses,
        "strict_21_mcnemar_p": exact_mcnemar_p(wins, losses),
        "valid_pair_rate": valid_pairs / max(1, genrm_cnt),
        "natural_pair_rate": natural_pairs / max(1, genrm_cnt),
        "forced_call_rate": forced_calls / max(1, total_calls),
        "trunc_call_rate": trunc_calls / max(1, total_calls),
        "m_equiv_mv": m_equiv,
        "p_j": pj,
        "p_j1": pj1,
        "p_j2": pj2,
        "rho": rho,
        "pos_bias_b": b_prob,
        "pos_bias_b_mixed": b_mixed,
        "duplicate_equiv_pairs": duplicate_equiv_pairs,
        "beta_logit": beta_logit,
        "snr_swap": snr_swap,
        "y1_mv_ok": y1_n,
        "y2_ru_ok": y2_n,
        "neither": neither_n,
        "y1_pairs": dict(y1_pairs),
        "y2_pairs": dict(y2_pairs),
        "neither_pairs": dict(neither_pairs),
        "theorem1": thm1,
        "extra_tok_pct": 100.0 * (cost["raw_tokens"] - base_mv["raw_tokens"]) / max(1e-9, base_mv["raw_tokens"]),
        "wall_seq_sim_s": avg_wall,
        **cost,
        "combined_adapt_c3_genrm": combined_adapt_c3_genrm,
        "ci_vs_mv": paired_bootstrap_diff(full_hits, mv_hits, n_boot=2000, seed=42),
        "close_ci_vs_mv": paired_bootstrap_diff(close_genrm_hits, close_mv_hits, n_boot=2000, seed=42) if close_genrm_hits else None,
        "vs_matched_sc": matched_sc,
        "hits": full_hits,
    }
