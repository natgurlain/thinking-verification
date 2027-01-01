"""Unit tests, cross-cell AST audit, and mock E2E dry-run for Run 5B (`v5b_eval`)."""

from __future__ import annotations

import ast
import builtins
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from v5b_eval import (
    compute_3axis_cost,
    compute_split_gated_extra_sc,
    compute_trace_length_within_auroc,
    dedup_unseen_items,
    evaluate_strict_swapped_genrm,
    simulate_adapt_c3_lock,
    simulate_asc,
    simulate_esc,
    simulate_logprob_weighted_sc,
    simulate_majority_lock,
    simulate_mv_k,
)


def _mk_path(ans: str, ok: int, n_tok: int = 1000, lp: float = -0.2) -> dict:
    return {
        "answer": ans,
        "correct": ok,
        "n_tokens": n_tok,
        "raw_tokens": n_tok,
        "forced_tokens": 0,
        "finish_reason": "stop",
        "has_close_think": True,
        "is_loop": False,
        "lp_feats": [lp, lp, lp],
    }


def test_dedup_unseen_items_fail_closed() -> None:
    block = [
        "Find the exact number of integer solutions to this very specific polynomial equation over the integers today.",
    ]
    cands = [
        {"id": "ok_1", "question": "A completely unique physics problem about a pendulum swinging in vacuum.", "gold": "42"},
        {"id": "exact", "question": block[0], "gold": "1"},
        {"id": "ngram", "question": "Prefix words added here " + block[0] + " suffix words.", "gold": "2"},
        {"id": "empty_gold", "question": "Some unique question", "gold": ""},
        {"id": "blocked_id", "question": "Unique question with blocked id", "gold": "5"},
        {"id": "jacc", "question": "Find the exact number of integer solutions to this very specific polynomial equation over integers", "gold": "3"},
        {"id": "self_dup", "question": "A completely unique physics problem about a pendulum swinging in vacuum.", "gold": "42"},
    ]
    kept, rep = dedup_unseen_items(cands, block, blocklist_ids={"blocked_id"}, ngram_n=13, jaccard_thresh=0.70)
    assert [x["id"] for x in kept] == ["ok_1"], kept
    assert rep["input_count"] == 7
    assert rep["retained_count"] == 1
    assert rep["excluded_count"] == 6
    assert rep["excluded_by_reason"]["empty_question_or_gold"] == 1
    assert rep["excluded_by_reason"]["blocked_id"] == 1
    assert rep["excluded_by_reason"]["exact_match"] >= 1


def test_stopping_baselines_exact() -> None:
    # q1: unanimous A (correct) across all 8 -> Majority-Lock stops at t=5 (5-0 > 3), ESC(w=2) at t=2, ASC at t=3
    q1 = {
        "id": "q1", "benchmark": "b", "task_type": "mc", "gold": "A", "stage0_wall_seconds": 8.0,
        "paths": [_mk_path("A", 1, 100, -0.1) for _ in range(8)],
    }
    # q2: 5 B (wrong) vs 3 A (correct) -> close split, Maj-Lock stops at t=8 (or t=7: 4-3 not > 1)
    q2 = {
        "id": "q2", "benchmark": "b", "task_type": "mc", "gold": "A", "stage0_wall_seconds": 8.0,
        "paths": [_mk_path("B", 0, 200, -0.9), _mk_path("A", 1, 100, -0.1)] * 3 + [_mk_path("B", 0, 200, -0.9), _mk_path("B", 0, 200, -0.9)],
    }
    recs = [q1, q2]
    mv = simulate_mv_k(recs, 8, active_params_b=3.0)
    assert mv["acc"] == 0.5
    assert math.isclose(mv["raw_tokens"], (800 + 1300) / 2.0)

    ml = simulate_majority_lock(recs, 8, active_params_b=3.0, mv_hits=mv["hits"])
    assert ml["acc"] == mv["acc"]  # strictly lossless!
    assert ml["raw_tokens"] < mv["raw_tokens"]

    esc = simulate_esc(recs, 8, window=2, active_params_b=3.0, mv_hits=mv["hits"])
    assert esc["avg_paths"] < mv["avg_paths"]

    asc = simulate_asc(recs, 8, beta_thresh=0.90, active_params_b=3.0, mv_hits=mv["hits"])
    assert asc["avg_paths"] < mv["avg_paths"]

    c3 = simulate_adapt_c3_lock(recs, 8, active_params_b=3.0, mv_hits=mv["hits"])
    assert c3["raw_tokens"] < mv["raw_tokens"]

    # Logprob-weighted SC prefers high-lp A over low-lp B even on 5-3!
    lpsc = simulate_logprob_weighted_sc(recs, 8, active_params_b=3.0, temp=0.5, mv_hits=mv["hits"])
    assert lpsc["acc"] == 1.0


def test_trace_length_within_auroc() -> None:
    recs = [
        {
            "id": "m1", "benchmark": "b", "task_type": "mc", "gold": "A",
            "paths": [_mk_path("A", 1, 100), _mk_path("A", 1, 120), _mk_path("B", 0, 900), _mk_path("B", 0, 950)],
        },
        {
            "id": "easy", "benchmark": "b", "task_type": "mc", "gold": "A",
            "paths": [_mk_path("A", 1, 500) for _ in range(4)],
        },
    ]
    res = compute_trace_length_within_auroc(recs, k=4, n_boot=200, seed=1)
    assert res["n_mixed"] == 1
    assert math.isclose(res["within_q_auroc"], 1.0)


def test_split_gated_extra_sc_and_strict_swapped_genrm_e2e() -> None:
    # 3 items: q_easy (unanimous), q_flip_win (MV wrong, GenRM (2,1) wins), q_split (MV right, GenRM (1,1) keeps MV)
    base_records = [
        {
            "id": "q_easy", "benchmark": "sg", "task_type": "mc", "gold": "A", "stage0_wall_seconds": 8.0,
            "paths": [_mk_path("A", 1, 100) for _ in range(8)],
        },
        {
            "id": "q_win", "benchmark": "sg", "task_type": "mc", "gold": "B", "stage0_wall_seconds": 8.0,
            "paths": [_mk_path("A", 0, 100)] * 5 + [_mk_path("B", 1, 100)] * 3,
        },
        {
            "id": "q_keep", "benchmark": "sg", "task_type": "mc", "gold": "A", "stage0_wall_seconds": 8.0,
            "paths": [_mk_path("A", 1, 100)] * 5 + [_mk_path("B", 0, 100)] * 3,
        },
        {
            "id": "q_loss", "benchmark": "sg", "task_type": "mc", "gold": "A", "stage0_wall_seconds": 8.0,
            "paths": [_mk_path("A", 1, 100)] * 5 + [_mk_path("B", 0, 100)] * 3,
        },
    ]
    extra_by_id = {
        "q_win": {"id": "q_win", "stage1_wall_seconds": 4.0, "extra_paths": [_mk_path("B", 1, 100)] * 4},
        "q_keep": {"id": "q_keep", "stage1_wall_seconds": 4.0, "extra_paths": [_mk_path("A", 1, 100)] * 4},
        "q_loss": {"id": "q_loss", "stage1_wall_seconds": 4.0, "extra_paths": [_mk_path("A", 1, 100)] * 4},
    }
    ex = compute_split_gated_extra_sc(base_records, extra_by_id, k=8, close_margin=2, extra_ms=(1, 2, 3, 4), active_params_b=3.0)
    assert ex["close_n"] == 3
    assert ex["by_m"]["3"]["acc"] == 1.0  # q_win flips 5-3 -> 5-6 at m=3
    # stage1_wall_seconds MUST be included in MV@(8+m) sequential wall-time simulation!
    base_mv_wall = simulate_mv_k(base_records, 8, active_params_b=3.0)["wall_seq_sim_s"]
    assert ex["by_m"]["4"]["wall_seq_sim_s"] > base_mv_wall

    genrm_rows = [
        {
            "id": "q_win", "benchmark": "sg", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B",
            "v12": 2, "v21": 1, "forced_12": False, "forced_21": False, "trunc_12": False, "trunc_21": False,
            "tokens_genrm": 200, "wall_seconds": 2.0, "logodds_12_ru": 4.0, "logodds_21_ru": 3.0,
        },
        {
            "id": "q_keep", "benchmark": "sg", "task_type": "mc", "gold": "A", "mv_ans": "A", "runner_up": "B",
            "v12": 1, "v21": 1, "forced_12": False, "forced_21": False, "trunc_12": False, "trunc_21": False,
            "tokens_genrm": 200, "wall_seconds": 2.0, "logodds_12_ru": -2.0, "logodds_21_ru": 0.5,
        },
        {
            "id": "q_loss", "benchmark": "sg", "task_type": "mc", "gold": "A", "mv_ans": "A", "runner_up": "B",
            "v12": 2, "v21": 1, "forced_12": True, "forced_21": False, "trunc_12": True, "trunc_21": False,
            "tokens_genrm": 200, "wall_seconds": 2.0, "logodds_12_ru": 1.0, "logodds_21_ru": 2.0,
        },
    ]
    res = evaluate_strict_swapped_genrm(base_records, genrm_rows, k=8, extra_sc_summary=ex, active_params_b=3.0)
    assert res["n_close"] == 3
    assert res["strict_21_wins"] == 1
    assert res["strict_21_losses"] == 1
    assert math.isclose(res["trunc_call_rate"], 1.0 / 6.0)
    assert math.isclose(res["forced_call_rate"], 1.0 / 6.0)
    # Natural-only blocks q_loss forced overturn -> 100% accuracy!
    assert math.isclose(res["acc_natural_only"], 1.0)
    assert res["delta_fc_pp"] < 0.0
    assert res["vs_matched_sc"] is not None
    assert res["vs_matched_sc"]["common_close_n"] == 3
    # Because [A]*5+[B]*3 hits (c1>=3, c1-c2>=2) at t=3, Adapt-C3+Lock early-stops -> 0 GenRM calls
    assert res["combined_adapt_c3_genrm"]["genrm_invoked_n"] == 0
    # With interleaved paths [A,B,A,B,A,B,A,A], Adapt-C3+Lock reaches k=8 at 5-3 -> invokes GenRM!
    interleaved_recs = [
        {"id": "q_il", "benchmark": "sg", "task_type": "mc", "gold": "B", "stage0_wall_seconds": 8.0,
         "paths": [_mk_path("A", 0, 100), _mk_path("B", 1, 100)] * 3 + [_mk_path("A", 0, 100)] * 2},
    ]
    interleaved_gm = [
        {"id": "q_il", "benchmark": "sg", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B",
         "v12": 2, "v21": 1, "tokens_genrm": 200, "wall_seconds": 2.0, "logodds_12_ru": 3.0, "logodds_21_ru": 2.5},
    ]
    res_il = evaluate_strict_swapped_genrm(interleaved_recs, interleaved_gm, k=8, active_params_b=3.0, close_margin=2)
    assert res_il["combined_adapt_c3_genrm"]["genrm_invoked_n"] == 1
    assert math.isclose(res_il["combined_adapt_c3_genrm"]["acc"], 1.0)
    assert math.isclose(res["delta_fc_on_forced_pp"], 100.0 * (-1.0))  # q_loss forced overturn hurts -100 pp on forced subset
    assert res["n_forced_pairs"] == 1
    assert "wall_seq_sim_s" in res
    assert res["snr_swap"] is None  # only 1 Y=2 item, 2 Y=1 items
    assert math.isclose(res["m_equiv_mv"], 2.0)  # 200 tok / 100 tok per path
    c = compute_3axis_cost(1000, 3.0, 5.0)
    assert math.isclose(c["active_tflops"], 6.0)

    # Signed SNR check (inverted verifier -> negative snr_swap) & Theorem 1 rho=None check
    genrm_inv = [
        {"id": "q_win", "benchmark": "sg", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B", "v12": 2, "v21": 1, "logodds_12_ru": -3.0, "logodds_21_ru": -2.0, "tokens_genrm": 100},
        {"id": "q_keep", "benchmark": "sg", "task_type": "mc", "gold": "A", "mv_ans": "A", "runner_up": "B", "v12": 1, "v21": 2, "logodds_12_ru": 2.0, "logodds_21_ru": 3.0, "tokens_genrm": 100},
        {"id": "q_loss", "benchmark": "sg", "task_type": "mc", "gold": "A", "mv_ans": "A", "runner_up": "B", "v12": 1, "v21": 2, "logodds_12_ru": 1.5, "logodds_21_ru": 2.5, "tokens_genrm": 100},
    ]
    base_inv = base_records + [
        {"id": "q_win2", "benchmark": "sg", "task_type": "mc", "gold": "B", "stage0_wall_seconds": 8.0, "paths": [_mk_path("A", 0, 100)] * 5 + [_mk_path("B", 1, 100)] * 3}
    ]
    genrm_inv.append({"id": "q_win2", "benchmark": "sg", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B", "v12": 2, "v21": 1, "logodds_12_ru": -4.0, "logodds_21_ru": -3.0, "tokens_genrm": 100})
    r_inv = evaluate_strict_swapped_genrm(base_inv, genrm_inv, k=8, active_params_b=3.0)
    assert r_inv["snr_swap"] is not None and r_inv["snr_swap"] < 0.0
    # When only 1 valid mixed pair exists, rho is None -> pred_close_gain_pp must be omitted
    r_one = evaluate_strict_swapped_genrm(base_records[:2], genrm_rows[:1], k=8, active_params_b=3.0)
    assert r_one["rho"] is None
    assert "pred_close_gain_pp" not in r_one["theorem1"]

    # When neither-correct pairs shift b_prob != b_mixed, rho_star must use b_mixed consistently
    base_bm = [
        {"id": f"y1_{i}", "benchmark": "sg", "task_type": "mc", "gold": "A", "stage0_wall_seconds": 8.0, "paths": [_mk_path("A", 1, 100)] * 5 + [_mk_path("B", 0, 100)] * 3}
        for i in range(4)
    ] + [
        {"id": "y2_0", "benchmark": "sg", "task_type": "mc", "gold": "B", "stage0_wall_seconds": 8.0, "paths": [_mk_path("A", 0, 100)] * 5 + [_mk_path("B", 1, 100)] * 3},
        {"id": "n_0", "benchmark": "sg", "task_type": "mc", "gold": "C", "stage0_wall_seconds": 8.0, "paths": [_mk_path("A", 0, 100)] * 5 + [_mk_path("B", 0, 100)] * 3},
        {"id": "n_1", "benchmark": "sg", "task_type": "mc", "gold": "C", "stage0_wall_seconds": 8.0, "paths": [_mk_path("A", 0, 100)] * 5 + [_mk_path("B", 0, 100)] * 3},
    ]
    gm_bm = [
        {"id": "y1_0", "benchmark": "sg", "task_type": "mc", "gold": "A", "mv_ans": "A", "runner_up": "B", "v12": 1, "v21": 2, "tokens_genrm": 100},
        {"id": "y1_1", "benchmark": "sg", "task_type": "mc", "gold": "A", "mv_ans": "A", "runner_up": "B", "v12": 1, "v21": 2, "tokens_genrm": 100},
        {"id": "y1_2", "benchmark": "sg", "task_type": "mc", "gold": "A", "mv_ans": "A", "runner_up": "B", "v12": 1, "v21": 1, "tokens_genrm": 100},
        {"id": "y1_3", "benchmark": "sg", "task_type": "mc", "gold": "A", "mv_ans": "A", "runner_up": "B", "v12": 2, "v21": 1, "tokens_genrm": 100},
        {"id": "y2_0", "benchmark": "sg", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B", "v12": 1, "v21": 1, "tokens_genrm": 100},
        {"id": "n_0", "benchmark": "sg", "task_type": "mc", "gold": "C", "mv_ans": "A", "runner_up": "B", "v12": 2, "v21": 2, "tokens_genrm": 100},
        {"id": "n_1", "benchmark": "sg", "task_type": "mc", "gold": "C", "mv_ans": "A", "runner_up": "B", "v12": 2, "v21": 2, "tokens_genrm": 100},
    ]
    r_bm = evaluate_strict_swapped_genrm(base_bm, gm_bm, k=8, active_params_b=3.0)
    assert not math.isclose(r_bm["pos_bias_b"], r_bm["pos_bias_b_mixed"])
    t1 = r_bm["theorem1"]
    V_chk = math.sqrt((t1["p_j"] ** 2 - t1["b"] ** 2) * ((1.0 - t1["p_j"]) ** 2 - t1["b"] ** 2))
    p_agree_at_star = 1.0 - 2.0 * t1["p_j"] * (1.0 - t1["p_j"]) - 2.0 * (t1["b"] ** 2) + 2.0 * t1["rho_star"] * V_chk
    assert math.isclose((t1["p_j"] - 0.5) - (t1["pi_top2"] - 0.5) * p_agree_at_star, 0.0, abs_tol=1e-12)

    # Symmetric prompt_tokens accounting: prompt_tokens_genrm MUST be charged to Full-GenRM raw_tokens & m_equiv_mv
    pt_recs = [
        {"id": "q_pt", "benchmark": "sg", "task_type": "mc", "gold": "B", "stage0_wall_seconds": 8.0,
         "paths": [dict(_mk_path("A", 0, 100), prompt_tokens=(80 if idx == 0 else 0)) if idx % 2 == 0 else dict(_mk_path("B", 1, 100), prompt_tokens=0) for idx in range(6)]
                  + [dict(_mk_path("A", 0, 100), prompt_tokens=0)] * 2},
    ]
    pt_gm = [
        {"id": "q_pt", "benchmark": "sg", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B",
         "v12": 2, "v21": 1, "tokens_genrm": 200, "prompt_tokens_genrm": 340, "wall_seconds": 2.0},
    ]
    r_pt = evaluate_strict_swapped_genrm(pt_recs, pt_gm, k=8, active_params_b=3.0)
    # Stage 0 total = 8*100 + 80 = 880 (avg_path_tok = 110); Stage 2 total = 200 + 340 = 540 -> raw_tokens = 1420
    assert math.isclose(r_pt["raw_tokens"], 1420.0)
    assert math.isclose(r_pt["m_equiv_mv"], 540.0 / 110.0)
    assert math.isclose(r_pt["combined_adapt_c3_genrm"]["raw_tokens"], 1420.0)


def test_notebook_ast_and_skip_special_tokens_gate() -> None:
    nb_path = REPO_ROOT / "qwen4_pgr_v5b_eval.ipynb"
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 10

    full_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert '"skip_special_tokens": False' in full_src, "CRITICAL: skip_special_tokens=False missing!"
    assert "PRE-FLIGHT FAILED" in full_src, "CRITICAL: hard </think> pre-flight assertion missing!"

    # Parse every code cell cleanly
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(code_cells):
        ast.parse(src, filename=f"nb_code_cell_{i}")

    # Track defined names across cells to catch obvious cross-cell typos
    defined = set(dir(builtins)) | {"__name__", "__file__", "globals", "locals"}
    for i, src in enumerate(code_cells):
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    defined.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name != "*":
                        defined.add(a.asname or a.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                defined.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                defined.add(node.name)

    # Specifically verify all key cross-cell symbols referenced in Cells 6-9 are defined
    required = [
        "eval_items", "generate_one", "split_think_and_answer", "extract_clean_answer",
        "extract_verdict_strict", "_extract_12_logodds_ru", "simulate_mv_k",
        "simulate_majority_lock", "simulate_asc", "simulate_esc",
        "simulate_logprob_weighted_sc", "simulate_adapt_c3_lock",
        "compute_trace_length_within_auroc", "compute_split_gated_extra_sc",
        "evaluate_strict_swapped_genrm", "sync_to_drive", "restore_from_drive",
        "PROMPT_HAS_OPEN_THINK", "DEFAULT_STOP_TOKENS", "IS_MAGISTRAL", "normalize_think_tags",
        "ACTIVE_PARAMS_B", "K_SAMPLES", "EXTRA_SC_M", "CLOSE_SPLIT_MARGIN",
        "compute_lp_telemetry", "OPTION_LETTERS", "extract_mc_answer", "extract_forced_math_answer",
        "detect_repetition_loop", "strip_lhs_assignment", "answers_equivalent_v5", "rank_answer_clusters",
        "is_close_split", "exact_mcnemar_p", "paired_bootstrap_diff", "_load_done_ids", "_load_jsonl_dedup",
    ]
    missing = [s for s in required if s not in defined]
    assert not missing, f"Missing cross-cell symbols: {missing}"

    # Verify caps_by_b is defined unconditionally in Cell 4 (not trapped in an else branch!)
    cell4_tree = ast.parse("".join(nb["cells"][4]["source"]))
    else_Body_if = None
    for node in cell4_tree.body:
        if isinstance(node, ast.If):
            top_if_stores = [
                n.id for stmt in node.body for n in ast.walk(stmt)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            ]
            if any("DEDUP_FILE" in ast.dump(stmt) or "dedup_unseen_items" in ast.dump(stmt) for stmt in node.orelse):
                else_stores = [
                    n.id for stmt in node.orelse for n in ast.walk(stmt)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                ]
                assert "caps_by_b" in else_stores, "caps_by_b must be assigned before locked-manifest if/else!"
                for sub in node.orelse:
                    if isinstance(sub, ast.If) and "LOCKED_RUN5B_550_IDS" in ast.dump(sub.test):
                        else_Body_if = sub
    assert else_Body_if is not None, "LOCKED_RUN5B_550_IDS branch not found in Cell 4!"


def test_embedded_cell3_live_exec() -> None:
    """Execute embedded Cell 3 verbatim in an isolated namespace to catch any runtime bugs."""
    import tempfile
    nb_path = REPO_ROOT / "qwen4_pgr_v5b_eval.ipynb"
    nb = json.loads(nb_path.read_text())
    cell3_src = "".join(nb["cells"][3]["source"])
    ns: dict = {}
    exec(compile(cell3_src, "v5b_cell3_embedded.py", "exec"), ns)

    # compute_lp_telemetry (4-arg version)
    lp_f = ns["compute_lp_telemetry"]("<think>wait hmm let me check</think>\n\\boxed{A}", [-0.1, -0.5, -0.2], "stop", False)
    assert isinstance(lp_f, list) and len(lp_f) == 9

    # normalize_think_tags (Magistral)
    assert ns["normalize_think_tags"]("[THINK]abc[/THINK]\\boxed{1}") == "<think>abc</think>\\boxed{1}"

    # _extract_12_logodds_ru returns None when first dict has only '1' (no '2')
    assert ns["_extract_12_logodds_ru"]([{"1": -0.1, "3": -2.0}, {"1": -0.2, "2": -1.5}], 2) is None
    assert math.isclose(ns["_extract_12_logodds_ru"]([{"1": -0.2, "2": -1.0}], 2), -0.8)

    # extract_verdict_strict (single definition from v5_genrm)
    assert ns["extract_verdict_strict"]("reasoning</think>\nFINAL_VERDICT: \\boxed{2}", True) == 2
    assert ns["extract_verdict_strict"]("unfinished <think> FINAL_VERDICT: 1", True) is None

    # dedup_unseen_items + stopping + extra SC + strict swapped GenRM inside Cell 3 ns
    kept, _ = ns["dedup_unseen_items"](
        [{"id": "a", "question": "A fresh question about orbits in space.", "gold": "4"}],
        ["Totally unrelated block question about matrices."],
    )
    assert len(kept) == 1
    recs = [
        {"id": "q1", "benchmark": "b", "task_type": "mc", "gold": "B", "stage0_wall_seconds": 8.0,
         "paths": [_mk_path("A", 0, 100), _mk_path("B", 1, 100)] * 3 + [_mk_path("A", 0, 100)] * 2},
        {"id": "q2", "benchmark": "b", "task_type": "mc", "gold": "A", "stage0_wall_seconds": 8.0, "paths": [_mk_path("A", 1, 100)] * 8},
    ]
    c3 = ns["simulate_adapt_c3_lock"](recs, 8, active_params_b=3.0)
    assert 0.0 <= c3["acc"] <= 1.0
    ex = ns["compute_split_gated_extra_sc"](
        recs, {"q1": {"id": "q1", "stage1_wall_seconds": 2.0, "extra_paths": [_mk_path("B", 1, 100)] * 4}},
        k=8, close_margin=2, extra_ms=(1, 2, 3, 4), active_params_b=3.0,
    )
    assert ex["close_n"] == 1
    gm = [{"id": "q1", "benchmark": "b", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B", "v12": 2, "v21": 1, "tokens_genrm": 150, "wall_seconds": 1.0, "logodds_12_ru": 2.0, "logodds_21_ru": 2.5}]
    ev = ns["evaluate_strict_swapped_genrm"](recs, gm, k=8, extra_sc_summary=ex, active_params_b=3.0, close_margin=2)
    assert math.isclose(ev["acc"], 1.0)
    assert ev["combined_adapt_c3_genrm"]["genrm_invoked_n"] == 1

    # _load_done_ids & _load_jsonl_dedup
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        tf.write(json.dumps({"id": "x1", "v": 1}) + "\n")
        tf.write("{corrupt line\n")
        tf.write(json.dumps({"id": "x1", "v": 2}) + "\n")
        tf_path = tf.name
    try:
        assert ns["_load_done_ids"](tf_path) == {"x1"}
        dd = ns["_load_jsonl_dedup"](tf_path)
        assert len(dd) == 1 and dd[0]["v"] == 2
    finally:
        Path(tf_path).unlink(missing_ok=True)


def test_omnimath_grader_equivalence_regressions() -> None:
    import time
    from v5_genrm import answers_equivalent_v5
    cases = [
        (r"\binom{34}{9}", "52451256"),
        (r"36\cdot 2^{2009}+36", r"9\cdot 2^{2011}+36"),
        (r"\binom{n-1}{2}", "(n-1)(n-2)/2"),
        (r"\[10^5\]", "100000"),
        (r"\boxed{16}", "16"),
        ("(x,y,z)=(2,4,6)", "(2, 4, 6)"),
        ("4{,}012{,}013{,}006{,}001", "4012013006001"),
        (r"\[A=-7\]", "-7"),
        (r"2^{27}-2^{11}", "134215680"),
        (r"\sqrt{16}", "4"),
        (r"\dfrac{1}{a_0}=9", "9"),
        (r"\frac{B}{A}=-1", "-1"),
        ("8282 = 91^2+1", "8282"),
        (r"\dfrac{BT}{BM}=\sqrt{2}", r"\sqrt{2}"),
        (r"\Delta T = -\frac{a}{c_v V}", r"-\frac{a}{c_v V}"),
    ]
    for a, b in cases:
        assert answers_equivalent_v5(a, b, "math"), f"Expected equivalent: {a!r} vs {b!r}"
    # Must NOT produce false positives
    for a, b in [
        ("16", "17"),
        ("(2,4,6)", "(2,6,4)"),
        (r"\binom{34}{9}", "52451255"),
        ("0", r"0 \text{(the zero matrix)}"),
        ("e", "2.718281828459045"),
        ("1e-7", "0"),
        ("10^20 + 500", r"10^{20} + \sqrt{2}"),
        ("10^40 + 500", "10^40"),
        (r"9\cdot 2^{2011}", r"36\cdot 2^{2009}+36"),
        (r"10^{40} + \sqrt{2}", r"10^{40} + \sqrt{3}"),
        ("x^2 = 4", "4"),
        ("1/0", "2/0"),
        (r"\boxed{1}+\boxed{2}", "2"),
        (r"\sqrt 16", "6"),
        ("x+y=5", "x-y=5"),
        ("1 = 0", "0"),
        ("2+2 = 5", "5"),
        ("0 = 5", "5"),
        ("3x = 12", "12"),
        ("x^2 - 1 = 0", "0"),
        ("a := 5", "5"),
    ]:
        assert not answers_equivalent_v5(a, b, "math"), f"False positive: {a!r} vs {b!r}"
    # DoS / injection safety: must finish quickly without executing code or hanging
    t0 = time.perf_counter()
    for a, b in [
        ("9^9^9", "1"),
        ("999999999!", "1"),
        ("(x+1)^100000", "1"),
        ("__import__('os').system('echo x')", "0"),
    ]:
        assert not answers_equivalent_v5(a, b, "math"), f"Unexpected match on unsafe input: {a!r}"
    assert time.perf_counter() - t0 < 2.0, "Grader DoS guard too slow!"


if __name__ == "__main__":
    test_dedup_unseen_items_fail_closed()
    test_stopping_baselines_exact()
    test_trace_length_within_auroc()
    test_split_gated_extra_sc_and_strict_swapped_genrm_e2e()
    test_notebook_ast_and_skip_special_tokens_gate()
    test_embedded_cell3_live_exec()
    test_omnimath_grader_equivalence_regressions()
    print("ALL v5b_eval TESTS PASSED")
