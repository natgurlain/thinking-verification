"""Offline-replay PGR controller, baselines (CoT/MV/CW-SC), calibration metrics, and temp scaling."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from grader import answers_equivalent, cand_label, cand_matches_gold


def compute_ece(confidences: Sequence[float], correctness: Sequence[int], n_bins: int = 10) -> Tuple[float, List[dict]]:
    """Compute Expected Calibration Error (M=10 equal-width bins, paper Sec 3)."""
    assert len(confidences) == len(correctness)
    n = len(confidences)
    if n == 0:
        return 0.0, []
    ece = 0.0
    bins = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i for i, c in enumerate(confidences)
            if (lo <= c < hi) or (b == n_bins - 1 and lo <= c <= hi)
        ]
        if not idxs:
            bins.append({"bin": b, "lo": lo, "hi": hi, "count": 0, "conf": None, "acc": None})
            continue
        mean_conf = sum(confidences[i] for i in idxs) / len(idxs)
        mean_acc = sum(correctness[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(mean_acc - mean_conf)
        bins.append(
            {
                "bin": b,
                "lo": lo,
                "hi": hi,
                "count": len(idxs),
                "conf": mean_conf,
                "acc": mean_acc,
            }
        )
    return ece, bins


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Rank-based AUROC (Wilcoxon-Mann-Whitney), handling ties."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    pairs = sorted((s, y) for s, y in zip(scores, labels))
    n = len(pairs)
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    n_pos = len(pos)
    n_neg = len(neg)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def softmax_scaled(logprobs: Sequence[float], temperature: float) -> List[float]:
    inv_t = 1.0 / max(temperature, 1e-4)
    vals = [x * inv_t for x in logprobs]
    mx = max(vals)
    exps = [math.exp(v - mx) for v in vals]
    s = sum(exps)
    return [e / s for e in exps]


def fit_temperature(logprob_rows: Sequence[Sequence[float]], target_indices: Sequence[int]) -> float:
    """1D grid+golden search for temperature minimizing NLL on candidate logprobs."""
    if not logprob_rows:
        return 1.0

    def nll(temp: float) -> float:
        total = 0.0
        for row, tgt in zip(logprob_rows, target_indices):
            probs = softmax_scaled(row, temp)
            total -= math.log(max(probs[tgt], 1e-12))
        return total / len(logprob_rows)

    grid = [0.25, 0.35, 0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]
    best_t = min(grid, key=nll)
    # Local refinement
    lo = max(0.1, best_t * 0.5)
    hi = min(15.0, best_t * 2.0)
    for _ in range(20):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if nll(m1) < nll(m2):
            hi = m2
        else:
            lo = m1
    return 0.5 * (lo + hi)


def _argmax_idx(vals: Sequence[float]) -> int:
    return max(range(len(vals)), key=lambda i: vals[i])


def simulate_pgr_question(
    item: dict,
    readout: dict,
    *,
    k_budget: int,
    tau_stop: float = 0.7,
    tau_switch: float = 0.2,
    ans_temp: float = 1.0,
    path_temp: float = 1.0,
    use_t0_exit: bool = True,
    filter_rho: Optional[float] = None,
    checkpoints: Sequence[int] = (256, 512, 1024),
) -> dict:
    """Replay PGR Algorithm 1 on pre-sampled paths + pre-read checkpoints for one question.

    Critical invariants (audited against paper Sec 2.2, 4 & C.1):
    - `t=0` reads ONLY the initial candidate set (`init_candidates`, excluding NOTA from
      argmax trigger), NEVER leaking finished-path answers.
    - MC candidate indices map to option letters (`A`, `B`, ...) via `cand_label`.
    - Open-ended checkpoints may carry expanded causal `cands` lists per entry.
    - Quick-answer tokens (open-ended) and discarded Fail path tokens are ALL charged
      to `total_tokens`.
    - Soft fusion over valid paths handles new answers absent from `candidates` via
      `p_T^{ans}(NOTA)`.
    - `pred_in_paths` checks whether `pred` matches ANY sampled path answer in budget
      (and `t0_exit` is always flagged separately so `absent_recovery` excludes it).
    """
    task_type = item["task_type"]
    gold = item["gold"]
    init_candidates: List[str] = list(readout["init_candidates"])  # does NOT include NOTA
    n_init = len(init_candidates)
    quick_tokens = int(item.get("quick_tokens", 0))

    # Helper to apply optional temperature scaling to stored raw logprobs
    def _ans_probs(entry: dict) -> List[float]:
        if ans_temp != 1.0 and "raw_lps" in entry:
            return softmax_scaled(entry["raw_lps"], ans_temp)
        return list(entry["probs"])

    def _path_prob(entry: dict) -> float:
        if path_temp != 1.0 and "raw_lps" in entry:
            return softmax_scaled(entry["raw_lps"], path_temp)[0]
        return float(entry["p_yes"])

    def _entry_cands(entry: Optional[dict]) -> List[str]:
        if entry is not None and "cands" in entry and entry["cands"] is not None:
            return list(entry["cands"])
        return init_candidates

    # Optional pre-reasoning top-p candidate filtering for MC (paper Sec 4, eq. filter)
    kept_mc_indices: Optional[set] = None
    if filter_rho is not None and task_type == "mc" and n_init > 0 and readout.get("t0_ans") is not None:
        p0_all = _ans_probs(readout["t0_ans"])
        order = sorted(range(n_init), key=lambda i: p0_all[i], reverse=True)
        kept: List[int] = []
        cum = 0.0
        for idx_i in order:
            kept.append(idx_i)
            cum += p0_all[idx_i]
            if cum >= filter_rho:
                break
        kept_mc_indices = set(kept)

    def _apply_mc_filter(probs: List[float], n_c: int) -> List[float]:
        if kept_mc_indices is None or task_type != "mc" or n_c != n_init:
            return probs
        masked = [
            (probs[i] if (i in kept_mc_indices or i >= n_c) else 0.0)
            for i in range(len(probs))
        ]
        s = sum(masked)
        return [m / s for m in masked] if s > 0.0 else probs

    # Pre-reasoning check at t=0
    if use_t0_exit and n_init > 0 and readout.get("t0_ans") is not None:
        t0_entry = readout["t0_ans"]
        t0_cands = _entry_cands(t0_entry)
        n_t0 = len(t0_cands)
        if n_t0 > 0:
            p0 = _ans_probs(t0_entry)
            best_i = _argmax_idx(p0[:n_t0])
            if p0[best_i] >= tau_stop:
                pred = cand_label(best_i, t0_cands[best_i], task_type)
                return {
                    "id": item["id"],
                    "pred": pred,
                    "correct": int(answers_equivalent(pred, gold, task_type)),
                    "tokens": quick_tokens,
                    "n_valid": 0,
                    "n_failed": 0,
                    "n_succeed": 0,
                    "t0_exit": 1,
                    "n_full": 0,
                    "pred_in_paths": 0,
                }

    # Walk sampled paths (exclude greedy slot 0 for fair MV/CW-SC/PGR k-budget comparison)
    sampled_paths = item["sampled_paths"]
    path_readouts = readout["paths"]
    valid_records: List[Tuple[float, Dict[str, float]]] = []
    total_tokens = quick_tokens
    n_failed = 0
    n_succeed = 0
    n_full = 0

    for pi in range(min(len(sampled_paths), len(path_readouts))):
        if len(valid_records) >= k_budget:
            break
        p_info = sampled_paths[pi]
        pr = path_readouts[pi]
        path_len = int(p_info["n_tokens"])
        forced_toks = int(p_info.get("forced_tokens", 0))
        ckpt_map: Dict[str, dict] = pr["checkpoints"]

        stopped = False
        failed = False
        stop_tokens = path_len + forced_toks
        chosen_ans_entry = ckpt_map["T"]["ans"]
        chosen_path_entry = ckpt_map["T"]["path"]

        for ck in checkpoints:
            key = str(ck)
            if ck >= path_len or key not in ckpt_map:
                continue
            c_ans = ckpt_map[key]["ans"]
            c_path = ckpt_map[key]["path"]
            ck_cands = _entry_cands(c_ans)
            n_ck = len(ck_cands)
            pa = _apply_mc_filter(_ans_probs(c_ans), n_ck) if c_ans is not None else []
            pp = _path_prob(c_path)
            if n_ck > 0 and pa:
                best_i = _argmax_idx(pa[:n_ck])
                if pa[best_i] >= tau_stop:
                    stopped = True
                    n_succeed += 1
                    stop_tokens = ck
                    chosen_ans_entry = c_ans
                    chosen_path_entry = c_path
                    break
            if pp < tau_switch:
                failed = True
                n_failed += 1
                stop_tokens = ck
                break

        total_tokens += stop_tokens
        if failed:
            continue

        if not stopped:
            n_full += 1

        chosen_cands = _entry_cands(chosen_ans_entry)
        n_ch = len(chosen_cands)
        pa_final = _apply_mc_filter(_ans_probs(chosen_ans_entry), n_ch) if chosen_ans_entry is not None else []
        pp_final = _path_prob(chosen_path_entry)

        # Build soft vote map using canonical labels (option letter for MC, text for open)
        dist: Dict[str, float] = {}
        for i, cand in enumerate(chosen_cands):
            if i < len(pa_final):
                dist[cand_label(i, cand, task_type)] = pa_final[i]
        nota_prob = pa_final[n_ch] if len(pa_final) > n_ch else 0.0
        final_ans = p_info.get("answer")
        if not stopped and final_ans is not None:
            in_dist = any(answers_equivalent(final_ans, lbl, task_type) for lbl in dist)
            if not in_dist and nota_prob > 0.0:
                # Preserve novel answer weighted by p_T^{ans}(NOTA) (paper Sec 2.2)
                dist[final_ans] = nota_prob

        valid_records.append((pp_final, dist))

    # Fallback if every sampled path triggered Fail: use the best-path-prob finished T read
    if not valid_records:
        best_pi = max(
            range(len(path_readouts)),
            key=lambda i: _path_prob(path_readouts[i]["checkpoints"]["T"]["path"]),
        )
        p_info = sampled_paths[best_pi]
        t_ans_entry = path_readouts[best_pi]["checkpoints"]["T"]["ans"]
        t_cands = _entry_cands(t_ans_entry)
        n_tc = len(t_cands)
        pa_final = _apply_mc_filter(_ans_probs(t_ans_entry), n_tc) if t_ans_entry is not None else []
        pp_final = _path_prob(path_readouts[best_pi]["checkpoints"]["T"]["path"])
        dist = {cand_label(i, c, task_type): pa_final[i] for i, c in enumerate(t_cands) if i < len(pa_final)}
        if not dist and p_info.get("answer"):
            dist[p_info["answer"]] = 1.0
        valid_records.append((pp_final, dist))

    # Aggregate valid paths: sum_i p_i^{path} * p_i^{ans}(c)
    agg: Dict[str, float] = {}
    for w, dist in valid_records:
        for cand, prob in dist.items():
            # Merge equivalent open-ended strings into existing key
            merged = None
            if task_type != "mc":
                for existing in agg:
                    if answers_equivalent(cand, existing, task_type):
                        merged = existing
                        break
            key = merged if merged is not None else cand
            agg[key] = agg.get(key, 0.0) + w * prob

    pred = max(agg.keys(), key=lambda k: agg[k]) if agg else None
    pred_in_paths = int(
        pred is not None
        and any(
            p.get("answer") is not None and answers_equivalent(pred, p.get("answer"), task_type)
            for p in sampled_paths[:k_budget]
        )
    )
    return {
        "id": item["id"],
        "pred": pred,
        "correct": int(answers_equivalent(pred, gold, task_type)),
        "tokens": total_tokens,
        "n_valid": len(valid_records),
        "n_failed": n_failed,
        "n_succeed": n_succeed,
        "t0_exit": 0,
        "n_full": n_full,
        "pred_in_paths": pred_in_paths,
    }


def evaluate_baselines(items: Sequence[dict], readouts: Sequence[dict], k_values: Sequence[int]) -> dict:
    """Compute CoT (greedy), Majority Vote@k, and CW-SC@k using exact same pre-sampled paths."""
    by_id_r = {r["id"]: r for r in readouts}
    cot_correct = []
    cot_tokens = []
    for it in items:
        g = it["greedy_path"]
        cot_correct.append(int(answers_equivalent(g.get("answer"), it["gold"], it["task_type"])))
        cot_tokens.append(int(g["n_tokens"]) + int(g.get("forced_tokens", 0)))

    res: dict = {
        "cot": {
            "acc": sum(cot_correct) / len(items),
            "avg_tokens": sum(cot_tokens) / len(items),
        },
        "mv": {},
        "cwsc": {},
    }

    for k in k_values:
        mv_corr, cw_corr, toks = [], [], []
        for it in items:
            task = it["task_type"]
            gold = it["gold"]
            r = by_id_r[it["id"]]
            paths = it["sampled_paths"][:k]
            pr = r["paths"][:k]
            toks.append(sum(int(p["n_tokens"]) + int(p.get("forced_tokens", 0)) for p in paths))

            mv_buckets: List[Tuple[str, float]] = []
            cw_buckets: List[Tuple[str, float]] = []
            for p, p_rd in zip(paths, pr):
                ans = p.get("answer")
                if ans is None:
                    continue
                w = float(p_rd.get("cwsc_p_yes", 0.5))
                found = False
                for i, (rep, cnt) in enumerate(mv_buckets):
                    if answers_equivalent(ans, rep, task):
                        mv_buckets[i] = (rep, cnt + 1.0)
                        cw_buckets[i] = (cw_buckets[i][0], cw_buckets[i][1] + w)
                        found = True
                        break
                if not found:
                    mv_buckets.append((ans, 1.0))
                    cw_buckets.append((ans, w))
            mv_pred = max(mv_buckets, key=lambda x: x[1])[0] if mv_buckets else None
            cw_pred = max(cw_buckets, key=lambda x: x[1])[0] if cw_buckets else None
            mv_corr.append(int(answers_equivalent(mv_pred, gold, task)))
            cw_corr.append(int(answers_equivalent(cw_pred, gold, task)))

        res["mv"][str(k)] = {"acc": sum(mv_corr) / len(items), "avg_tokens": sum(toks) / len(items)}
        res["cwsc"][str(k)] = {"acc": sum(cw_corr) / len(items), "avg_tokens": sum(toks) / len(items)}
    return res


def compute_within_question_auroc(
    grouped_scores: Sequence[Sequence[float]],
    grouped_labels: Sequence[Sequence[int]],
) -> Tuple[Optional[float], int]:
    """Mean AUROC computed strictly across mixed-outcome questions (0 < sum(y) < len(y)).

    Isolates genuine sibling-path discrimination from easy-vs-hard prompt difficulty.
    Returns (mean_auroc, n_mixed_questions).
    """
    assert len(grouped_scores) == len(grouped_labels)
    aucs: List[float] = []
    for scores, labels in zip(grouped_scores, grouped_labels):
        if len(scores) < 2:
            continue
        pos = sum(1 for y in labels if y == 1)
        if pos == 0 or pos == len(labels):
            continue
        auc = compute_auroc(scores, labels)
        if auc is not None:
            aucs.append(auc)
    if not aucs:
        return None, 0
    return sum(aucs) / len(aucs), len(aucs)


def _sigmoid(x: float) -> float:
    xc = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-xc))


def apply_platt(logit: float, a: float, b: float) -> float:
    """Apply 2-parameter Platt calibration sigma(a * logit + b)."""
    return _sigmoid(a * logit + b)


def fit_platt_scaling(
    logits: Sequence[float],
    labels: Sequence[int],
    *,
    l2: float = 1e-3,
    max_iter: int = 60,
) -> Tuple[float, float]:
    """Fit 2-parameter Platt scaling sigma(a * z + b) minimizing L2-regularized binary NLL.

    Unlike 1-scalar temperature scaling, the additive intercept `b` fixes domain base-rate shifts.
    """
    n = len(logits)
    if n == 0 or len(labels) != n:
        return 1.0, 0.0
    pos = sum(1 for y in labels if y == 1)
    if pos == 0 or pos == n:
        # Constant labels: fall back to neutral slope and regularized prior shift
        prior = min(max(pos / n, 1e-2), 1.0 - 1e-2)
        return 1.0, math.log(prior / (1.0 - prior))

    a, b = 1.0, 0.0

    def _loss(aa: float, bb: float) -> float:
        tot = 0.0
        for z, y in zip(logits, labels):
            p = min(max(_sigmoid(aa * z + bb), 1e-12), 1.0 - 1e-12)
            tot -= y * math.log(p) + (1 - y) * math.log(1.0 - p)
        return tot / n + 0.5 * l2 * ((aa - 1.0) ** 2 + bb ** 2)

    cur_loss = _loss(a, b)
    for _ in range(max_iter):
        ga = l2 * (a - 1.0)
        gb = l2 * b
        haa = l2
        hab = 0.0
        hbb = l2
        for z, y in zip(logits, labels):
            p = _sigmoid(a * z + b)
            diff = p - y
            w = p * (1.0 - p)
            ga += diff * z / n
            gb += diff / n
            haa += w * z * z / n
            hab += w * z / n
            hbb += w / n
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            break
        da = -(hbb * ga - hab * gb) / det
        db = -(-hab * ga + haa * gb) / det
        step = 1.0
        improved = False
        while step >= 1e-4:
            na = max(1e-3, a + step * da)
            nb = b + step * db
            nl = _loss(na, nb)
            if nl < cur_loss:
                a, b, cur_loss = na, nb, nl
                improved = True
                break
            step *= 0.5
        if not improved or (abs(step * da) < 1e-6 and abs(step * db) < 1e-6):
            break
    return a, b


def log_odds_weight(p: float, eps: float = 1e-4) -> float:
    """Numerically stable log-odds logit(p) = log(p / (1 - p)) to avoid sigmoid saturation."""
    pc = min(max(p, eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def paired_bootstrap_ci(
    acc_a: Sequence[int],
    acc_b: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap 95% CI for mean(acc_a - acc_b) and two-sided exact McNemar p-value."""
    import random

    assert len(acc_a) == len(acc_b)
    n = len(acc_a)
    if n == 0:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n10": 0, "n01": 0, "mcnemar_p": 1.0}
    diffs = [int(a) - int(b) for a, b in zip(acc_a, acc_b)]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot_means = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    ci_lo = boot_means[int(0.025 * n_boot)]
    ci_hi = boot_means[min(n_boot - 1, int(0.975 * n_boot))]

    n10 = sum(1 for a, b in zip(acc_a, acc_b) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(acc_a, acc_b) if a == 0 and b == 1)
    nd = n10 + n01
    if nd == 0:
        pval = 1.0
    elif nd <= 500:
        k_min = min(n10, n01)
        tail = sum(math.comb(nd, k) for k in range(k_min + 1)) * (0.5 ** nd)
        pval = min(1.0, 2.0 * tail)
    else:
        z = (abs(n10 - n01) - 1.0) / math.sqrt(nd)
        pval = math.erfc(max(z, 0.0) / math.sqrt(2.0))
    return {
        "diff": mean_diff,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "n10": n10,
        "n01": n01,
        "mcnemar_p": pval,
    }
