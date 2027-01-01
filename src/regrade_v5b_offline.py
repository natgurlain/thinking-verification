"""Offline Run 5B symmetric re-grading audit using upgraded exact math/tuple/binomial grader.

Reads raw archived JSONL files read-only (never modifies raw Run 5B files) and emits:
  - results/g4_v5b_eval/REGRADED_OFFLINE_AUDIT.md
  - results/g4_v5b_eval/v5b_regraded_summary.json

Symmetrically re-grades ALL Stage 0, Stage 1, and Stage 2 methods (`MV@8`, `Majority-Lock`,
`ASC`, `ESC`, `Adapt-C3+Lock`, `MV@(8+1..4)` with `stage1_wall_seconds` accounting,
`Full-GenRM`, `Full-GenRM` natural-only, and `Adapt-C3+Lock+GenRM`), and audits
duplicate/prose-equivalent `(mv_ans, runner_up)` pairs and GenRM truncation rates.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from v5_genrm import answers_equivalent_v5  # noqa: E402
from v5b_eval import (  # noqa: E402
    compute_split_gated_extra_sc,
    compute_trace_length_within_auroc,
    evaluate_strict_swapped_genrm,
    simulate_adapt_c3_lock,
    simulate_asc,
    simulate_esc,
    simulate_majority_lock,
    simulate_mv_k,
)


def _strip_hits(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if k not in ("hits", "close_hits", "close_hits_by_id")}


def main() -> None:
    res_dir = REPO_ROOT / "results" / "g4_v5b_eval"
    metrics = json.loads((res_dir / "v5b_metrics.json").read_text())
    stage0 = metrics["stage0_summary"]
    paths_rows = [
        json.loads(ln)
        for ln in (res_dir / "v5b_paths_meta.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    extra_map: Dict[str, Dict[str, Any]] = {}
    for ln in (res_dir / "v5b_extra_sc.jsonl").read_text().splitlines():
        if not ln.strip():
            continue
        r_ex = json.loads(ln)
        iid = str(r_ex["id"])
        extra_map[iid] = r_ex
    genrm_rows = [
        json.loads(ln)
        for ln in (res_dir / "v5b_genrm.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    genrm_by_bm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for g in genrm_rows:
        genrm_by_bm[g["benchmark"]].append(g)

    by_bm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    flips_up: List[Dict[str, Any]] = []
    flips_down: List[Dict[str, Any]] = []

    for r in paths_rows:
        gold = r["gold"]
        tt = r["task_type"]
        new_paths = []
        for p in r["paths"]:
            old_ok = int(p["correct"])
            new_ok = int(answers_equivalent_v5(p.get("answer"), gold, tt)) if p.get("answer") is not None else 0
            if new_ok != old_ok:
                rec = {"id": r["id"], "benchmark": r["benchmark"], "gold": gold, "pred": p.get("answer")}
                (flips_up if new_ok > old_ok else flips_down).append(rec)
            np = dict(p)
            np["correct_old"] = old_ok
            np["correct"] = new_ok
            new_paths.append(np)
        rr = dict(r)
        rr["paths"] = new_paths
        if rr["id"] in extra_map:
            ex_orig = extra_map[rr["id"]]
            ex_copy = dict(ex_orig)
            ex_ps = []
            for ep in ex_orig.get("extra_paths", []):
                ep2 = dict(ep)
                ep2["correct"] = int(answers_equivalent_v5(ep.get("answer"), gold, tt)) if ep.get("answer") is not None else 0
                ex_ps.append(ep2)
            ex_copy["extra_paths"] = ex_ps
            extra_map[rr["id"]] = ex_copy
        by_bm[r["benchmark"]].append(rr)

    summary: Dict[str, Any] = {
        "by_benchmark": {},
        "flips_up_count": len(flips_up),
        "flips_down_count": len(flips_down),
    }

    md_lines = [
        "# Run 5B Offline Symmetric Re-Graded Audit (Exact AST/SymPy Grader)",
        "",
        "Raw archived JSONL files were **NOT** modified. Re-grading symmetrically evaluates **all** Stage 0, Stage 1, and Stage 2 baselines (`MV@8`, `Majority-Lock`, `ASC`, `ESC`, `Adapt-C3+Lock`, `MV@(8+1..4)` with corrected `stage1_wall_seconds`, `Full-GenRM`, `Full-GenRM` natural-only, and `Adapt-C3+Lock+GenRM`).",
        "- Exact rational/integer SymPy expressions (`is_rational`) require exact algebraic zero (`sp.cancel(ea - eb) == 0`), eliminating floating-point `1e-30` relative-tolerance false positives (e.g., `omnimath_2479`: `9·2^{2011}` vs `36·2^{2009}+36`).",
        "- LaTeX math thousands-separators `{,}` between digits are stripped (`omnimath_398`: `4{,}012{,}013{,}006{,}001` == `4012013006001`), and polynomial LHS powers (`x^2 = 4`) are rejected in `_extract_single_rhs`.",
        "- Note: `v5b_paths_meta.jsonl` omits per-token `lp_feats` to keep repo artifacts compact, so exact vote ties break by `(non_truncated, first_seen_idx)` in offline replay (`1` tie-break item difference on `omnimath_4174`).",
        f"- **Path flips `0 → 1`:** `{len(flips_up)}`",
        f"- **Path flips `1 → 0` (regressions):** `{len(flips_down)}`",
        "",
        "## 1. Primary Symmetric Accuracy & Stopping Table",
        "",
        "| Scope (`n`) | Old `avg@1` | Regr. `avg@1` | Old `MV@8` | Regr. `MV@8` | Regr. `O@8` | Regr. `Maj-Lock` | Regr. `ASC` | Regr. `ESC` | Regr. `Adapt-C3` (Tok) | Regr. `MV@(8+2)` | Regr. `MV@(8+4)` | Regr. `GenRM` | Regr. `GenRM (Nat)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    clean_bms = ("beyondaime", "omnimath_hard", "supergpqa_hard_test")
    scopes = [
        ("beyondaime", by_bm["beyondaime"], genrm_by_bm["beyondaime"]),
        ("omnimath_hard", by_bm["omnimath_hard"], genrm_by_bm["omnimath_hard"]),
        ("supergpqa_hard_test", by_bm["supergpqa_hard_test"], genrm_by_bm["supergpqa_hard_test"]),
        ("clean_470", [x for bm in clean_bms for x in by_bm[bm]], [g for bm in clean_bms for g in genrm_by_bm[bm]]),
        ("ugphysics", by_bm["ugphysics"], genrm_by_bm["ugphysics"]),
        ("overall_550", [x for bm in (*clean_bms, "ugphysics") for x in by_bm[bm]], genrm_rows),
    ]

    for sc_name, items, sc_genrm in scopes:
        n = len(items)
        if n == 0:
            continue
        old_avg1 = sum(sum(p["correct_old"] for p in r["paths"]) / len(r["paths"]) for r in items) / n
        new_avg1 = sum(sum(p["correct"] for p in r["paths"]) / len(r["paths"]) for r in items) / n
        old_ora = sum(any(p["correct_old"] for p in r["paths"]) for r in items) / n
        new_ora = sum(any(p["correct"] for p in r["paths"]) for r in items) / n
        if sc_name == "clean_470":
            old_mv = sum(stage0[bm]["mv_k"]["acc"] * stage0[bm]["mv_k"]["n"] for bm in clean_bms) / sum(stage0[bm]["mv_k"]["n"] for bm in clean_bms)
        elif sc_name == "overall_550":
            old_mv = float(stage0["overall"]["mv_k"]["acc"])
        else:
            old_mv = float(stage0[sc_name]["mv_k"]["acc"])

        mv = simulate_mv_k(items, 8, active_params_b=3.0)
        mv_hits = mv["hits"]
        ml = simulate_majority_lock(items, 8, active_params_b=3.0, mv_hits=mv_hits)
        asc = simulate_asc(items, 8, beta_thresh=0.95, active_params_b=3.0, mv_hits=mv_hits)
        esc = simulate_esc(items, 8, window=2, active_params_b=3.0, mv_hits=mv_hits)
        c3 = simulate_adapt_c3_lock(items, 8, active_params_b=3.0, mv_hits=mv_hits)
        ex = compute_split_gated_extra_sc(items, extra_map, k=8, close_margin=2, extra_ms=(1, 2, 3, 4), active_params_b=3.0)
        grm = evaluate_strict_swapped_genrm(items, sc_genrm, k=8, extra_sc_summary=ex, active_params_b=3.0, close_margin=2)
        tlen = compute_trace_length_within_auroc(items, k=8)

        row_d = {
            "n": n,
            "old_avg1": old_avg1,
            "new_avg1": new_avg1,
            "old_mv8": old_mv,
            "new_mv8": mv["acc"],
            "old_oracle8": old_ora,
            "new_oracle8": new_ora,
            "trace_length_auroc": tlen,
            "majority_lock": _strip_hits(ml),
            "asc": _strip_hits(asc),
            "esc": _strip_hits(esc),
            "adapt_c3_lock": _strip_hits(c3),
            "extra_sc": {mk: _strip_hits(mval) for mk, mval in ex["by_m"].items()},
            "genrm": _strip_hits(grm),
            "new_mv12": ex["by_m"]["4"]["acc"],
            "new_genrm": grm["acc"],
            "new_genrm_natural_only": grm["acc_natural_only"],
        }
        summary["by_benchmark"][sc_name] = row_d
        md_lines.append(
            f"| `{sc_name}` (`{n}`) | {old_avg1*100:.2f}% | **{new_avg1*100:.2f}%** | "
            f"{old_mv*100:.2f}% | **{mv['acc']*100:.2f}%** | **{new_ora*100:.2f}%** | "
            f"{ml['acc']*100:.2f}% | {asc['acc']*100:.2f}% | {esc['acc']*100:.2f}% | "
            f"{c3['acc']*100:.2f}% ({c3['raw_tokens']:.0f}) | "
            f"{ex['by_m']['2']['acc']*100:.2f}% | {ex['by_m']['4']['acc']*100:.2f}% | "
            f"{grm['acc']*100:.2f}% | {grm['acc_natural_only']*100:.2f}% |"
        )

    md_lines += [
        "",
        "## 2. Stage 2 `Full-GenRM` Truncation, Position-Bias & Duplicate-Cluster Audit",
        "",
        "| Scope | Close `n` | Dup `a1≡a2` | Mixed `(y1, y2)` | Trunc Call% | `W/L` (`p`) | `p_j` (`p_j1`, `p_j2`) | `ρ` | `b_slotA` | `β_logit` | `MV@8` Wall(s) | `MV@(8+4)` Wall(s) | `GenRM` Wall(s) |",
        "|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sc_name, _, _ in scopes:
        if sc_name not in summary["by_benchmark"]:
            continue
        rd = summary["by_benchmark"][sc_name]
        g = rd["genrm"]
        pj_s = f"{g['p_j']:.3f}" if g["p_j"] is not None else "n/a"
        pj1_s = f"{g['p_j1']:.3f}" if g["p_j1"] is not None else "n/a"
        pj2_s = f"{g['p_j2']:.3f}" if g["p_j2"] is not None else "n/a"
        rho_s = f"{g['rho']:.3f}" if g["rho"] is not None else "n/a"
        bl_s = f"{g['beta_logit']:+.2f}" if g["beta_logit"] is not None else "n/a"
        mv_w = (
            stage0["overall"]["mv_k"]["wall_seq_sim_s"] if sc_name == "overall_550"
            else (
                sum(stage0[bm]["mv_k"]["wall_seq_sim_s"] * stage0[bm]["mv_k"]["n"] for bm in clean_bms) / 470.0
                if sc_name == "clean_470"
                else stage0[sc_name]["mv_k"]["wall_seq_sim_s"]
            )
        )
        ex4_w = rd["extra_sc"]["4"]["wall_seq_sim_s"]
        md_lines.append(
            f"| `{sc_name}` | {g['n_close']} | {g['duplicate_equiv_pairs']} | "
            f"`({g['y1_mv_ok']}, {g['y2_ru_ok']})` | {g['trunc_call_rate']*100:.1f}% | "
            f"`{g['strict_21_wins']}W/{g['strict_21_losses']}L` (`{g['strict_21_mcnemar_p']:.3f}`) | "
            f"{pj_s} (`{pj1_s}`, `{pj2_s}`) | {rho_s} | `{g['pos_bias_b']:+.3f}` | `{bl_s}` | "
            f"{mv_w:.1f} | {ex4_w:.1f} | {g['wall_seq_sim_s']:.1f} |"
        )

    seen_q = set()
    sample_up = []
    for f in flips_up:
        if f["id"] not in seen_q:
            seen_q.add(f["id"])
            sample_up.append(f)
    summary["sample_flips_up_items"] = sample_up[:25]
    summary["flips_down_items"] = flips_down[:25]

    if sample_up:
        md_lines += ["", "## 3. Sample Recovered False-Negative Items (`0 → 1`)"]
        for f in sample_up[:15]:
            md_lines.append(f"- `{f['id']}` (`{f['benchmark']}`): gold=`{f['gold']}` vs pred=`{f['pred']}`")
    if flips_down:
        md_lines += ["", "## 4. Regressions (`1 → 0`) — Inspect!"]
        for f in flips_down[:15]:
            md_lines.append(f"- `{f['id']}` (`{f['benchmark']}`): gold=`{f['gold']}` vs pred=`{f['pred']}`")

    (res_dir / "REGRADED_OFFLINE_AUDIT.md").write_text("\n".join(md_lines) + "\n")
    (res_dir / "v5b_regraded_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
