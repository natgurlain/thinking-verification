"""Independently verify Paper 1 headline statistics from raw per-item JSONLs and summary JSON."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import sympy  # noqa: F401  # fail fast instead of silently degrading answers_equivalent_v5

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from v5_genrm import answers_equivalent_v5  # noqa: E402

SUMMARY_PATH = ROOT / "results" / "g4_master" / "G4_PAPER1_COMPLETE_SUMMARY.json"
RAW_DIR = ROOT / "results" / "g4_master" / "raw"
V5B_GENRM = ROOT / "results" / "g4_v5b_eval" / "v5b_genrm.jsonl"
V5B_META = ROOT / "results" / "g4_v5b_eval" / "v5b_paths_meta.jsonl"
CLEAN430_PATH = ROOT / "results" / "g4_v5b_eval" / "locked_clean430_items.json"


def _assert_close(label: str, actual: float, expected: float, tol: float = 1e-3) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: expected {expected}, got {actual} (tol={tol})")
    print(f"  OK  {label}: {actual:.4f} (expected {expected})")


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _pair_stats(rows: list[dict]) -> dict:
    n = len(rows)
    y1s: list[int] = []
    wins = 0
    losses = 0
    trunc_calls = 0
    forced_calls = 0
    total_calls = 0
    z12_ok: list[int] = []
    z21_ok: list[int] = []
    for r in rows:
        t = r.get("task_type", "math")
        y1 = bool(answers_equivalent_v5(r["mv_ans"], r["gold"], t))
        y2 = bool(answers_equivalent_v5(r["runner_up"], r["gold"], t))
        total_calls += 2
        trunc_calls += int(bool(r.get("trunc_12"))) + int(bool(r.get("trunc_21")))
        forced_calls += int(bool(r.get("forced_12"))) + int(bool(r.get("forced_21")))
        v12, v21 = r.get("v12"), r.get("v21")
        if v12 == 2 and v21 == 1:
            if y2 and not y1:
                wins += 1
            elif y1 and not y2:
                losses += 1
        if y1 ^ y2:
            y1s.append(1 if y1 else 0)
            if v12 in (1, 2) and v21 in (1, 2):
                c12 = 1 if ((y1 and v12 == 1) or (y2 and v12 == 2)) else 0
                c21 = 1 if ((y1 and v21 == 2) or (y2 and v21 == 1)) else 0
                z12_ok.append(c12)
                z21_ok.append(c21)
    s_top2 = len(y1s) / n if n else 0.0
    pi = float(np.mean(y1s)) if y1s else 0.5
    if len(z12_ok) >= 2:
        a = np.array(z12_ok, dtype=float)
        b = np.array(z21_ok, dtype=float)
        pj = float(np.mean(np.concatenate([a, b])))
        pagree_emp = float(np.mean(a == b))
        rho = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 0 and np.std(b) > 0) else None
    else:
        pj, rho, pagree_emp = 0.5, None, 0.5
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "mcnemar_p": _exact_mcnemar_p(wins, losses),
        "s_top2": s_top2,
        "pi": pi,
        "pj": pj,
        "rho": rho,
        "pagree_emp": pagree_emp,
        "trunc_rate": trunc_calls / total_calls if total_calls else 0.0,
        "forced_rate": forced_calls / total_calls if total_calls else 0.0,
        "obs_pp": 100.0 * (wins - losses) / n if n else 0.0,
    }


def _prop4_unclipped(s_top2: float, pi: float, pj: float, rho: float | None, pagree_emp: float | None = None) -> float:
    if rho is None:
        pagree = pagree_emp if pagree_emp is not None else (pj**2 + (1.0 - pj) ** 2)
    else:
        pagree = pj**2 + (1.0 - pj) ** 2 + 2.0 * rho * pj * (1.0 - pj)
    return 100.0 * s_top2 * ((pj - 0.5) - (pi - 0.5) * pagree)


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    p1 = data["paper1"]
    raw_c = json.loads(CLEAN430_PATH.read_text(encoding="utf-8"))
    c430_ids = {x["id"] if isinstance(x, dict) else x for x in (raw_c["items"] if isinstance(raw_c, dict) else raw_c)}

    print("1. Raw per-item path verification (avg@1, Any-of-8):")
    for label, path, filt, blk, avg_exp, o8_exp in [
        ("Qwen4 Clean-430", V5B_META, True, p1["qwen4_clean430_ref"], 60.9012, 76.2791),
        ("Qwen3-32B Clean-430", RAW_DIR / "p1_qwen3_32b_clean430_paths_meta.jsonl", False, p1["qwen3_32b_clean430"], 50.7558, 67.4419),
        ("Magistral-24B Clean-430", RAW_DIR / "p1_magistral_clean430_paths_meta.jsonl", False, p1["magistral_clean430"], 43.4012, 63.4884),
        ("Qwen4 BA-100 20k", RAW_DIR / "p1_qwen4_ba100_paths_meta.jsonl", False, p1["qwen4_ba100_regen_20k_genrm"], 59.5000, 82.0000),
    ]:
        rows = _load_jsonl(path)
        if filt:
            rows = [r for r in rows if r["id"] in c430_ids]
            # v5b_paths_meta.jsonl stores pre-regrade `correct`; re-grade with answers_equivalent_v5
            regraded = [
                [int(bool(answers_equivalent_v5(p.get("answer"), r["gold"], r.get("task_type", "math")))) for p in r["paths"]]
                for r in rows
            ]
            avg1 = float(np.mean([c for item in regraded for c in item])) * 100.0
            o8 = float(np.mean([any(item) for item in regraded])) * 100.0
        else:
            avg1 = float(np.mean([p["correct"] for r in rows for p in r["paths"]])) * 100.0
            o8 = float(np.mean([any(p["correct"] for p in r["paths"]) for r in rows])) * 100.0
        _assert_close(f"{label} raw avg@1 (%)", avg1, avg_exp, 0.05)
        _assert_close(f"{label} raw Any-of-8 (%)", o8, o8_exp, 0.05)
        if not filt:
            _assert_close(f"{label} vs summary avg@1 (%)", avg1, blk["stage0_summary"]["overall"]["avg_at_1"] * 100.0, 1e-3)

    print("\n2. Raw per-item verdict verification (all 7 arms: p_j, rho, trunc%, forced%, exact McNemar p):")
    v5b_rows = [r for r in _load_jsonl(V5B_GENRM) if r["id"] in c430_ids]
    q4_ba_rows = _load_jsonl(RAW_DIR / "p1_qwen4_ba100_genrm_self.jsonl")
    q3_rows = _load_jsonl(RAW_DIR / "p1_qwen3_32b_clean430_genrm_self.jsonl")
    mag_rows = _load_jsonl(RAW_DIR / "p1_magistral_clean430_genrm_self.jsonl")
    qm_rows = _load_jsonl(RAW_DIR / "p1_genrm_magistral_on_qwen3_32b.jsonl")
    mq_rows = _load_jsonl(RAW_DIR / "p1_genrm_qwen4_on_magistral.jsonl")
    q4m_rows = _load_jsonl(RAW_DIR / "p1_genrm_magistral_on_qwen4_ba100.jsonl")

    for label, rows, pj_exp, rho_exp, trunc_exp, forced_exp, p_exp in [
        ("Qwen4 self (C430, 12k)", v5b_rows, 0.7838, 0.5303, 69.41, 69.41, 0.6875),
        ("Qwen4 self (BA-100, 20k)", q4_ba_rows, 0.6364, 0.607, 85.19, 85.19, 1.0000),
        ("Qwen3 self (C430, 20k)", q3_rows, 0.5897, 0.4742, 12.62, 20.87, 0.4531),
        ("Magistral self (C430, 20k)", mag_rows, 0.7857, 0.2983, 7.45, 69.86, 0.2266),
        ("Qwen3->Magistral (C430)", qm_rows, 0.5833, 0.3185, 8.74, 67.96, 0.7266),
        ("Qwen4->Magistral (BA-100)", q4m_rows, 0.6818, 0.2887, 11.11, 59.26, 1.0000),
        ("Magistral->Qwen4 (C430)", mq_rows, 0.8404, 0.6240, 60.28, 60.28, 0.0654),
    ]:
        st = _pair_stats(rows)
        _assert_close(f"{label} raw p_j", st["pj"], pj_exp, 0.005)
        assert st["rho"] is not None
        _assert_close(f"{label} raw rho", st["rho"], rho_exp, 0.005)
        _assert_close(f"{label} raw trunc (%)", st["trunc_rate"] * 100.0, trunc_exp, 0.25)
        _assert_close(f"{label} raw forced (%)", st["forced_rate"] * 100.0, forced_exp, 0.25)
        _assert_close(f"{label} raw strict (2,1) McNemar p", st["mcnemar_p"], p_exp, 5e-4)

    print("\n3. Leave-One-Dataset-Out (LODO) out-of-sample check (15 folds from raw JSONLs):")
    dsets = ["beyondaime", "omnimath_hard", "supergpqa_hard_test"]
    preds_all4: list[float] = []
    preds_jo: list[float] = []
    obs_all: list[float] = []
    for rows in [v5b_rows, q3_rows, mag_rows, qm_rows, mq_rows]:
        for ds in dsets:
            tr = [r for r in rows if r["benchmark"] != ds]
            te = [r for r in rows if r["benchmark"] == ds]
            st_tr = _pair_stats(tr)
            st_te = _pair_stats(te)
            preds_all4.append(_prop4_unclipped(st_tr["s_top2"], st_tr["pi"], st_tr["pj"], st_tr["rho"], st_tr["pagree_emp"]))
            preds_jo.append(_prop4_unclipped(st_te["s_top2"], st_te["pi"], st_tr["pj"], st_tr["rho"], st_tr["pagree_emp"]))
            obs_all.append(st_te["obs_pp"])
    y = np.array(obs_all)
    x4 = np.array(preds_all4)
    xj = np.array(preds_jo)
    nz = y != 0
    _assert_close("LODO all-4 Pearson r", float(np.corrcoef(x4, y)[0, 1]), 0.378, 0.005)
    _assert_close("LODO all-4 MAE (pp)", float(np.mean(np.abs(x4 - y))), 3.85, 0.05)
    assert int(np.sum(np.sign(x4[nz]) == np.sign(y[nz]))) == 9
    print("  OK  LODO all-4 non-zero sign match: 9/11")
    _assert_close("LODO judge-only Pearson r", float(np.corrcoef(xj, y)[0, 1]), 0.202, 0.005)
    _assert_close("LODO judge-only MAE (pp)", float(np.mean(np.abs(xj - y))), 6.21, 0.05)
    assert int(np.sum(np.sign(xj[nz]) == np.sign(y[nz]))) == 6
    print("  OK  LODO judge-only non-zero sign match: 6/11")

    print("\n4. Summary-JSON cross-check (early stopping, cross-family acc/cost, in-sample Prop. 4, BF16/FP8):")
    q4 = p1["qwen4_clean430_ref"]
    q3 = p1["qwen3_32b_clean430"]
    mag = p1["magistral_clean430"]
    for name, block, mv_exp, c3_exp, tok_save_exp in [
        ("Qwen4-35B-A3B", q4, 66.5116, 66.5116, -40.0),
        ("Qwen3-32B", q3, 55.3488, 55.3488, -45.9),
        ("Magistral-24B", mag, 52.0930, 52.3256, -34.6),
    ]:
        s0 = block["stage0_summary"]["overall"]
        _assert_close(f"{name} MV@8 (%)", s0["mv_k"]["acc"] * 100, mv_exp, 0.05)
        _assert_close(f"{name} Adapt-C3+Lock (%)", s0["adapt_c3_lock"]["acc"] * 100, c3_exp, 0.05)
        tok_save = (s0["adapt_c3_lock"]["avg_tokens"] / s0["mv_k"]["avg_tokens"] - 1.0) * 100.0
        _assert_close(f"{name} token change (%)", tok_save, tok_save_exp, 0.15)

    xf = p1["cross_family_genrm"]
    mq = xf["Magistral-24B -> Qwen4-35B (Clean-430)"]["overall"]
    qm = xf["Qwen3-32B -> Magistral-24B (Clean-430)"]["overall"]
    q4m = xf["Qwen4-35B -> Magistral-24B (BeyondAIME-100)"]["overall"]
    _assert_close("Magistral->Qwen4 acc (%)", mq["acc"] * 100, 53.7209, 0.05)
    _assert_close("Magistral->Qwen4 m_eq", mq["m_equiv_mv"], 0.44, 0.02)
    _assert_close("Qwen3->Magistral acc (%)", qm["acc"] * 100, 54.8837, 0.05)
    _assert_close("Qwen4->Magistral BA-100 acc (%)", q4m["acc"] * 100, 71.0, 0.05)
    _assert_close("Qwen4->Magistral BA-100 m_eq", q4m["m_equiv_mv"], 16.07, 0.05)

    arms = [
        q4["genrm_self_summary"]["overall"],
        p1["qwen4_ba100_regen_20k_genrm"]["genrm_self_summary"]["overall"],
        q3["genrm_self_summary"]["overall"],
        mag["genrm_self_summary"]["overall"],
        qm,
        q4m,
        mq,
    ]
    xs = np.array([float(a["theorem1"]["pred_close_gain_pp"]) for a in arms])
    ys = np.array([float(a["obs_close_gain_pp"]) for a in arms])
    _assert_close("In-sample unclipped Pearson r", float(np.corrcoef(xs, ys)[0, 1]), 0.9401, 5e-4)
    _assert_close("In-sample unclipped MAE (pp)", float(np.mean(np.abs(xs - ys))), 1.13, 0.02)
    assert int(np.sum(np.sign(xs) == np.sign(ys))) == 7
    print("  OK  In-sample unclipped sign match: 7/7")
    _assert_close("In-sample clipped Pearson r", float(np.corrcoef(np.maximum(0.0, xs), ys)[0, 1]), 0.8863, 5e-4)
    _assert_close("In-sample clipped MAE (pp)", float(np.mean(np.abs(np.maximum(0.0, xs) - ys))), 1.79, 0.02)

    q3_bf = _load_jsonl(RAW_DIR / "p1_qwen3_32b_bf16_on_fp8_close_cands.jsonl")
    mag_bf = _load_jsonl(RAW_DIR / "p1_magistral_bf16_on_fp8_close_cands.jsonl")
    assert len(q3_bf) == 30 and len(mag_bf) == 30
    q3_p = p1["qwen3_32b_bf16_vs_fp8_audit"]["judge_parity"]
    mag_p = p1["magistral_bf16_vs_fp8_audit"]["judge_parity"]
    _assert_close("Qwen3 flip agreement", q3_p["strict_21_flip_agreement"], 0.8333, 5e-4)
    _assert_close("Qwen3 log-odds r", q3_p["swapped_logodds_pearson_r"], 0.6178, 5e-4)
    _assert_close("Qwen3 BF16 p_j", q3_p["bf16_p_j"], 0.6538, 5e-4)
    _assert_close("Qwen3 FP8 p_j", q3_p["fp8_p_j"], 0.5000, 5e-4)
    _assert_close("Magistral flip agreement", mag_p["strict_21_flip_agreement"], 0.8333, 5e-4)
    _assert_close("Magistral log-odds r", mag_p["swapped_logodds_pearson_r"], 0.429, 0.005)
    _assert_close("Magistral BF16 p_j", mag_p["bf16_p_j"], 12 / 14, 5e-4)
    _assert_close("Magistral FP8 p_j", mag_p["fp8_p_j"], 12 / 14, 5e-4)
    assert data["total_trimmed_calls"] == 0 and data["total_kv_preemptions"] == 239
    print("  OK  total_trimmed_calls=0, total_kv_preemptions=239")

    print("\nALL PAPER 1 RAW-DATA & SUMMARY CHECKS VERIFIED.")


if __name__ == "__main__":
    main()
