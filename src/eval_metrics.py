"""Compute comprehensive PGR vs CoT / MV / CW-SC metrics, calibration, and temp scaling."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grader import answers_equivalent, cand_matches_gold
from pgr_controller import (
    compute_auroc,
    compute_ece,
    evaluate_baselines,
    fit_temperature,
    simulate_pgr_question,
    softmax_scaled,
)


def _load_jsonl(path: str) -> List[dict]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _collect_calibration_stats(
    items: List[dict],
    readouts: List[dict],
    ans_temp: float = 1.0,
    path_temp: float = 1.0,
) -> dict:
    by_r = {r["id"]: r for r in readouts}
    ans_confs, ans_corrs, ans_raw_rows, ans_tgts = [], [], [], []
    path_confs, path_corrs, path_raw_rows, path_tgts = [], [], [], []
    for it in items:
        r = by_r[it["id"]]
        gold = it["gold"]
        task = it["task_type"]
        init_cands = r["init_candidates"]

        # Include t=0 Answer Probability once per question
        if r.get("t0_ans") is not None:
            t0_cands = r["t0_ans"].get("cands", init_cands)
            t0_gidx = next(
                (i for i, c in enumerate(t0_cands) if cand_matches_gold(i, c, gold, task)),
                len(t0_cands),
            )
            raw0 = r["t0_ans"]["raw_lps"]
            probs0 = softmax_scaled(raw0, ans_temp) if ans_temp != 1.0 else r["t0_ans"]["probs"]
            pi0 = max(range(len(probs0)), key=lambda i: probs0[i])
            ans_confs.append(probs0[pi0])
            ans_corrs.append(int(pi0 == t0_gidx))
            ans_raw_rows.append(raw0)
            ans_tgts.append(t0_gidx)

        for p_info, pr in zip(it["sampled_paths"], r["paths"]):
            path_ok = int(answers_equivalent(p_info.get("answer"), gold, task))
            for ck_key, ck_val in pr["checkpoints"].items():
                if ck_val["ans"] is not None:
                    ck_cands = ck_val["ans"].get("cands", init_cands)
                    gold_idx = next(
                        (i for i, c in enumerate(ck_cands) if cand_matches_gold(i, c, gold, task)),
                        len(ck_cands),
                    )
                    raw = ck_val["ans"]["raw_lps"]
                    probs = softmax_scaled(raw, ans_temp) if ans_temp != 1.0 else ck_val["ans"]["probs"]
                    pred_i = max(range(len(probs)), key=lambda i: probs[i])
                    ans_confs.append(probs[pred_i])
                    ans_corrs.append(int(pred_i == gold_idx))
                    ans_raw_rows.append(raw)
                    ans_tgts.append(gold_idx)
                raw_p = ck_val["path"]["raw_lps"]
                pp = softmax_scaled(raw_p, path_temp)[0] if path_temp != 1.0 else ck_val["path"]["p_yes"]
                path_confs.append(pp)
                path_corrs.append(path_ok)
                path_raw_rows.append(raw_p)
                path_tgts.append(0 if path_ok == 1 else 1)

    ans_ece, ans_bins = compute_ece(ans_confs, ans_corrs)
    path_ece, path_bins = compute_ece(path_confs, path_corrs)
    return {
        "ans_ece": ans_ece,
        "ans_auroc": compute_auroc(ans_confs, ans_corrs),
        "ans_bins": ans_bins,
        "ans_n": len(ans_confs),
        "path_ece": path_ece,
        "path_auroc": compute_auroc(path_confs, path_corrs),
        "path_bins": path_bins,
        "path_n": len(path_confs),
        "_ans_raw_rows": ans_raw_rows,
        "_ans_tgts": ans_tgts,
        "_path_raw_rows": path_raw_rows,
        "_path_tgts": path_tgts,
        "_ans_confs": ans_confs,
        "_ans_corrs": ans_corrs,
        "_path_confs": path_confs,
        "_path_corrs": path_corrs,
    }


def _summarize_sims(sims: List[dict]) -> dict:
    n = len(sims)
    return {
        "acc": sum(s["correct"] for s in sims) / n,
        "avg_tokens": sum(s["tokens"] for s in sims) / n,
        "t0_exit_frac": sum(s["t0_exit"] for s in sims) / n,
        "avg_succeed": sum(s["n_succeed"] for s in sims) / n,
        "avg_failed": sum(s["n_failed"] for s in sims) / n,
        "avg_full": sum(s["n_full"] for s in sims) / n,
        "absent_recovery": sum(
            1 for s in sims if s["correct"] and not s["t0_exit"] and not s["pred_in_paths"]
        ) / n,
    }


def _eval_pgr_curve(items: List[dict], readouts: List[dict], k_values: List[int], **kwargs) -> dict:
    by_r = {r["id"]: r for r in readouts}
    out = {}
    for k in k_values:
        sims = [simulate_pgr_question(it, by_r[it["id"]], k_budget=k, **kwargs) for it in items]
        out[str(k)] = _summarize_sims(sims)
    return out


def eval_oof_temp_scaling(
    items: List[dict],
    readouts: List[dict],
    k_values: List[int],
    *,
    tau_stop: float = 0.7,
    tau_switch: float = 0.2,
    checkpoints=(256, 512, 1024),
) -> tuple[dict, dict, dict]:
    """Strict 2-fold out-of-fold temperature scaling (zero in-sample leakage)."""
    by_r = {r["id"]: r for r in readouts}
    fold_a = items[0::2]
    fold_b = items[1::2]
    if not fold_a or not fold_b:
        cal = _collect_calibration_stats(items, readouts)
        curve = _eval_pgr_curve(items, readouts, k_values, tau_stop=tau_stop, tau_switch=tau_switch, checkpoints=checkpoints)
        return curve, _strip_private(cal), {"ans_temp_a": 1.0, "ans_temp_b": 1.0, "path_temp_a": 1.0, "path_temp_b": 1.0, "ans_temp": 1.0, "path_temp": 1.0}

    ra = [by_r[x["id"]] for x in fold_a]
    rb = [by_r[x["id"]] for x in fold_b]
    cal_a_fit = _collect_calibration_stats(fold_a, ra)
    cal_b_fit = _collect_calibration_stats(fold_b, rb)

    at_a = fit_temperature(cal_a_fit["_ans_raw_rows"], cal_a_fit["_ans_tgts"])
    pt_a = fit_temperature(cal_a_fit["_path_raw_rows"], cal_a_fit["_path_tgts"])
    at_b = fit_temperature(cal_b_fit["_ans_raw_rows"], cal_b_fit["_ans_tgts"])
    pt_b = fit_temperature(cal_b_fit["_path_raw_rows"], cal_b_fit["_path_tgts"])

    # Evaluate fold_b with fold_a temps, and fold_a with fold_b temps
    curve = {}
    for k in k_values:
        sims = [
            simulate_pgr_question(
                it, by_r[it["id"]], k_budget=k, tau_stop=tau_stop, tau_switch=tau_switch,
                ans_temp=at_a, path_temp=pt_a, checkpoints=checkpoints,
            )
            for it in fold_b
        ] + [
            simulate_pgr_question(
                it, by_r[it["id"]], k_budget=k, tau_stop=tau_stop, tau_switch=tau_switch,
                ans_temp=at_b, path_temp=pt_b, checkpoints=checkpoints,
            )
            for it in fold_a
        ]
        curve[str(k)] = _summarize_sims(sims)

    cal_b_oof = _collect_calibration_stats(fold_b, rb, ans_temp=at_a, path_temp=pt_a)
    cal_a_oof = _collect_calibration_stats(fold_a, ra, ans_temp=at_b, path_temp=pt_b)
    ac = cal_a_oof["_ans_confs"] + cal_b_oof["_ans_confs"]
    ak = cal_a_oof["_ans_corrs"] + cal_b_oof["_ans_corrs"]
    pc = cal_a_oof["_path_confs"] + cal_b_oof["_path_confs"]
    pk = cal_a_oof["_path_corrs"] + cal_b_oof["_path_corrs"]
    ae, ab = compute_ece(ac, ak)
    pe, pb = compute_ece(pc, pk)
    cal_oof = {
        "ans_ece": ae, "ans_auroc": compute_auroc(ac, ak), "ans_bins": ab, "ans_n": len(ac),
        "path_ece": pe, "path_auroc": compute_auroc(pc, pk), "path_bins": pb, "path_n": len(pc),
    }
    params = {
        "ans_temp_a": at_a, "ans_temp_b": at_b, "ans_temp": 0.5 * (at_a + at_b),
        "path_temp_a": pt_a, "path_temp_b": pt_b, "path_temp": 0.5 * (pt_a + pt_b),
    }
    return curve, cal_oof, params


def _strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paths", required=True)
    p.add_argument("--untrained", required=True)
    p.add_argument("--trained", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--k-max", type=int, default=8)
    args = p.parse_args()

    items = _load_jsonl(args.paths)
    rd_u = _load_jsonl(args.untrained)
    rd_t = _load_jsonl(args.trained) if args.trained and Path(args.trained).exists() else None
    k_values = list(range(1, args.k_max + 1))

    # Align CW-SC weights onto trained readouts (same Pass 2 weights)
    cw_by_id = {r["id"]: [pr.get("cwsc_p_yes", 0.5) for pr in r["paths"]] for r in rd_u}
    if rd_t is not None:
        for r in rd_t:
            cws = cw_by_id.get(r["id"], [])
            for pr, cw in zip(r["paths"], cws):
                pr.setdefault("cwsc_p_yes", cw)

    by_bench = defaultdict(list)
    for it in items:
        by_bench[it["benchmark"]].append(it)

    results = {"k_values": k_values, "benchmarks": {}}
    # Fit post-hoc temperature scaling via 2-fold CV across questions for a fair temp-scaled baseline
    for bname, b_items in sorted(by_bench.items()):
        id_set = {it["id"] for it in b_items}
        bu = [r for r in rd_u if r["id"] in id_set]
        baselines = evaluate_baselines(b_items, bu, k_values)

        cal_u_full = _collect_calibration_stats(b_items, bu)
        pgr_u = _eval_pgr_curve(b_items, bu, k_values, tau_stop=0.7, tau_switch=0.2)
        pgr_ts, cal_ts, ts_params = eval_oof_temp_scaling(
            b_items, bu, k_values, tau_stop=0.7, tau_switch=0.2
        )

        b_res = {
            "n": len(b_items),
            "baselines": baselines,
            "pgr_untrained": pgr_u,
            "pgr_temp_scaled": pgr_ts,
            "temp_scaling_params": ts_params,
            "calib_untrained": _strip_private(cal_u_full),
            "calib_temp_scaled": cal_ts,
        }

        if rd_t is not None:
            bt = [r for r in rd_t if r["id"] in id_set]
            b_res["pgr_trained"] = _eval_pgr_curve(b_items, bt, k_values, tau_stop=0.7, tau_switch=0.2)
            b_res["calib_trained"] = _strip_private(_collect_calibration_stats(b_items, bt))

        results["benchmarks"][bname] = b_res

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"Saved metrics to {args.out}")
    for bname, br in results["benchmarks"].items():
        kmax = str(args.k_max)
        print(
            f"  {bname} (n={br['n']}): CoT={br['baselines']['cot']['acc']:.3f} | "
            f"MV@{kmax}={br['baselines']['mv'][kmax]['acc']:.3f} | "
            f"CW-SC@{kmax}={br['baselines']['cwsc'][kmax]['acc']:.3f} | "
            f"PGR-U@{kmax}={br['pgr_untrained'][kmax]['acc']:.3f} "
            f"(tok={br['pgr_untrained'][kmax]['avg_tokens']:.0f}, "
            f"ECE_a={br['calib_untrained']['ans_ece']:.3f}, ECE_p={br['calib_untrained']['path_ece']:.3f})"
            + (
                f" | PGR-T@{kmax}={br['pgr_trained'][kmax]['acc']:.3f} "
                f"(tok={br['pgr_trained'][kmax]['avg_tokens']:.0f}, "
                f"ECE_a={br['calib_trained']['ans_ece']:.3f}, ECE_p={br['calib_trained']['path_ece']:.3f})"
                if "pgr_trained" in br
                else ""
            )
        )


if __name__ == "__main__":
    main()
