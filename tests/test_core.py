"""Unit tests for PGR grader, prompts, offline-replay controller, and dedup invariants."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_calib_data import _build_answer_example
from datasets_loader import assert_zero_overlap, load_calib_train_sets, load_eval_sets
from eval_metrics import _collect_calibration_stats, _eval_pgr_curve, eval_oof_temp_scaling
from grader import answers_equivalent, cand_label, cand_matches_gold, cluster_open_candidates, extract_answer
from pgr_controller import (
    apply_platt,
    compute_auroc,
    compute_ece,
    compute_within_question_auroc,
    fit_platt_scaling,
    log_odds_weight,
    paired_bootstrap_ci,
    simulate_pgr_question,
)
from prompts import OPTION_LETTERS, build_answer_query, build_path_query


def test_answer_extraction_and_equiv():
    assert extract_answer("Therefore \\boxed{B}.", "mc", 4) == "B"
    assert extract_answer("Final: \\boxed{\\text{C}}", "mc", 10) == "C"
    assert extract_answer("So #### 1,234", "gsm8k") == "1234"
    assert answers_equivalent("1,234.0", "1234", "gsm8k")
    assert answers_equivalent("\\frac{2}{4}", "1/2", "math")
    assert answers_equivalent("\\frac{1}{2}", "0.5", "math")
    assert not answers_equivalent("1/2", "1/3", "math")


def test_cluster_open_candidates():
    reps, cnts = cluster_open_candidates(["1/2", "0.5", "2/4", "3", "3.0", None], "math", max_candidates=8)
    assert len(reps) == 2
    assert cnts == [3, 2]


def test_cyclic_answer_query_nota_last():
    q, letters, orig = build_answer_query(["x", "y", "z"], include_nota=True, cyclic_shift=1)
    assert letters == ["A", "B", "C", "D"]
    assert orig == [1, 2, 0, -1]
    assert "[D] None of the above" in q
    assert q.endswith("Best answer: [")
    pq = build_path_query()
    assert "[A] Yes" in pq and "[B] No" in pq and pq.endswith("Best answer: [")


def test_t0_early_exit_no_leakage_and_quick_tokens():
    item = {
        "id": "q1",
        "task_type": "math",
        "gold": "42",
        "quick_tokens": 111,
        "sampled_paths": [
            {"n_tokens": 500, "forced_tokens": 0, "answer": "99"},
        ],
    }
    readout = {
        "init_candidates": ["42", "99"],
        "t0_ans": {"probs": [0.85, 0.10, 0.05], "raw_lps": [-0.1, -2.0, -3.0]},
        "paths": [],
    }
    sim = simulate_pgr_question(item, readout, k_budget=1, tau_stop=0.7, tau_switch=0.2)
    assert sim["t0_exit"] == 1
    assert sim["correct"] == 1
    assert sim["tokens"] == 111  # quick tokens MUST be charged!


def test_fail_path_tokens_charged_and_nota_recovery():
    item = {
        "id": "q2",
        "task_type": "math",
        "gold": "18",
        "quick_tokens": 50,
        "sampled_paths": [
            {"n_tokens": 600, "forced_tokens": 0, "answer": "26"},  # fails at 256
            {"n_tokens": 400, "forced_tokens": 0, "answer": "18"},  # novel answer NOT in init_candidates
        ],
    }
    readout = {
        "init_candidates": ["26", "30"],
        "t0_ans": {"probs": [0.4, 0.3, 0.3], "raw_lps": [-1.0, -1.3, -1.3]},
        "paths": [
            {
                "checkpoints": {
                    "256": {
                        "ans": {"probs": [0.5, 0.3, 0.2], "raw_lps": [0.0, -0.5, -0.9]},
                        "path": {"p_yes": 0.10, "raw_lps": [-2.2, -0.1]},
                    },
                    "T": {
                        "ans": {"probs": [0.9, 0.05, 0.05], "raw_lps": [0.0, -3.0, -3.0]},
                        "path": {"p_yes": 0.10, "raw_lps": [-2.2, -0.1]},
                    },
                }
            },
            {
                "checkpoints": {
                    "256": {
                        "ans": {"probs": [0.1, 0.1, 0.8], "raw_lps": [-2.0, -2.0, 0.0]},
                        "path": {"p_yes": 0.80, "raw_lps": [-0.2, -1.6]},
                    },
                    "T": {
                        "ans": {"probs": [0.05, 0.05, 0.90], "raw_lps": [-3.0, -3.0, 0.0]},
                        "path": {"p_yes": 0.90, "raw_lps": [-0.1, -2.2]},
                    },
                }
            },
        ],
    }
    sim = simulate_pgr_question(item, readout, k_budget=1, tau_stop=0.7, tau_switch=0.2, use_t0_exit=False)
    # Path 0 fails at 256 (charged 256 tokens), path 1 runs full 400 tokens + 50 quick tokens = 706
    assert sim["n_failed"] == 1
    assert sim["tokens"] == 50 + 256 + 400
    assert sim["pred"] == "18"  # recovered via NOTA probability!
    assert sim["correct"] == 1


def test_ece_and_auroc():
    ece, _ = compute_ece([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0])
    assert abs(ece - 0.1) < 1e-9
    assert compute_auroc([0.1, 0.4, 0.8, 0.9], [0, 0, 1, 1]) == 1.0


def test_dedup_zero_overlap():
    eval_sets = load_eval_sets(n_mmlu_pro=20, n_math500=20, n_gsm8k=20)
    train_items, stats = load_calib_train_sets(eval_sets, n_math=20, n_gsm8k=20, n_mmlu=20)
    assert_zero_overlap(train_items, eval_sets)
    assert stats["total"] == 60


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(ch) for ch in text[:16]]


def test_mc_option_text_vs_letter_grading():
    # Option texts ("Nucleus", "Ribosome", "Mitochondria") vs gold letter ("C")
    options = ["Nucleus", "Ribosome", "Mitochondria"]
    assert cand_label(2, "Mitochondria", "mc") == "C"
    assert cand_matches_gold(2, "Mitochondria", "C", "mc")
    assert not cand_matches_gold(0, "Nucleus", "C", "mc")

    item = {
        "id": "mc1",
        "task_type": "mc",
        "gold": "C",
        "quick_tokens": 0,
        "sampled_paths": [{"n_tokens": 100, "forced_tokens": 0, "answer": "C"}],
    }
    readout = {
        "id": "mc1",
        "init_candidates": options,
        "t0_ans": {"probs": [0.05, 0.05, 0.85, 0.05], "raw_lps": [-3.0, -3.0, -0.1, -3.0]},
        "paths": [{
            "checkpoints": {
                "T": {
                    "ans": {"probs": [0.05, 0.05, 0.85, 0.05], "raw_lps": [-3.0, -3.0, -0.1, -3.0]},
                    "path": {"p_yes": 0.90, "raw_lps": [-0.1, -2.2]},
                }
            }
        }],
    }
    sim = simulate_pgr_question(item, readout, k_budget=1, tau_stop=0.7, tau_switch=0.2, use_t0_exit=True)
    assert sim["pred"] == "C"
    assert sim["correct"] == 1

    sim_no_t0 = simulate_pgr_question(item, readout, k_budget=1, tau_stop=0.7, tau_switch=0.2, use_t0_exit=False)
    assert sim_no_t0["pred"] == "C"
    assert sim_no_t0["correct"] == 1

    # Verify _build_answer_example maps gold letter "C" to displayed slot for "Mitochondria" (NOT NOTA)
    import random
    tok = _DummyTok()
    letter_ids = {ch: 32 + i for i, ch in enumerate(OPTION_LETTERS[:12])}
    ex = _build_answer_example(
        tok, letter_ids, [1, 2, 3], options, "C", "mc", random.Random(0),
        max_seq_len=512, drop_correct_prob=0.0,
    )
    assert ex is not None
    # With drop_correct_prob=0.0, target must be letter C (token id 34), NOT NOTA (letter D / id 35)
    assert ex["cand_token_ids"][ex["target_idx"]] == letter_ids["C"]

    # Verify calibration stats score MC option "C" as index 2 (NOT NOTA index 3)
    cal = _collect_calibration_stats([item], [readout])
    assert cal["ans_auroc"] is None or cal["ans_auroc"] >= 0.5
    assert cal["ans_ece"] < 0.2


def test_mc_preserve_option_letters_cyclic():
    q, letters, orig = build_answer_query(
        ["opt0", "opt1", "opt2"],
        include_nota=True,
        cyclic_shift=1,
        preserve_option_letters=True,
    )
    assert letters == ["B", "C", "A", "D"]
    assert orig == [1, 2, 0, -1]
    assert "[B] opt1" in q and "[C] opt2" in q and "[A] opt0" in q and "[D] None of the above" in q
    # With subsetted MC labels and explicit nota_letter
    q2, l2, o2 = build_answer_query(
        ["opt0", "opt2"],
        include_nota=True,
        cyclic_shift=1,
        option_labels=["A", "C"],
        preserve_option_letters=True,
        nota_letter="D",
    )
    assert l2 == ["C", "A", "D"]
    assert o2 == [1, 0, -1]
    assert "[D] None of the above" in q2


def test_per_checkpoint_expanded_candidates():
    item = {
        "id": "open1",
        "task_type": "math",
        "gold": "42",
        "quick_tokens": 20,
        "sampled_paths": [
            {"n_tokens": 400, "forced_tokens": 0, "answer": "10"},
            {"n_tokens": 400, "forced_tokens": 0, "answer": "42"},
        ],
    }
    readout = {
        "id": "open1",
        "init_candidates": ["10", "11"],
        "t0_ans": {"cands": ["10", "11"], "probs": [0.4, 0.3, 0.3], "raw_lps": [-1.0, -1.3, -1.3]},
        "paths": [
            {
                "checkpoints": {
                    "T": {
                        "ans": {"cands": ["10", "11"], "probs": [0.5, 0.2, 0.3], "raw_lps": [-0.7, -1.6, -1.2]},
                        "path": {"p_yes": 0.4, "raw_lps": [-0.9, -0.5]},
                    }
                }
            },
            {
                "checkpoints": {
                    "T": {
                        # Path 1 causally expanded candidate pool to include "42"
                        "ans": {"cands": ["10", "11", "42"], "probs": [0.1, 0.05, 0.80, 0.05], "raw_lps": [-2.3, -3.0, -0.2, -3.0]},
                        "path": {"p_yes": 0.9, "raw_lps": [-0.1, -2.2]},
                    }
                }
            },
        ],
    }
    sim = simulate_pgr_question(item, readout, k_budget=2, tau_stop=0.7, tau_switch=0.2, use_t0_exit=False)
    assert sim["pred"] == "42"
    assert sim["correct"] == 1
    assert sim["pred_in_paths"] == 1
    cal = _collect_calibration_stats([item], [readout])
    assert cal["ans_n"] == 3  # t0 + 2 path T checkpoints


def test_absent_recovery_excludes_t0_exit():
    item_t0 = {
        "id": "q_t0",
        "task_type": "math",
        "gold": "7",
        "quick_tokens": 10,
        "sampled_paths": [{"n_tokens": 100, "forced_tokens": 0, "answer": "9"}],
    }
    rd_t0 = {
        "id": "q_t0",
        "init_candidates": ["7", "9"],
        "t0_ans": {"cands": ["7", "9"], "probs": [0.9, 0.05, 0.05], "raw_lps": [-0.1, -3.0, -3.0]},
        "paths": [{"checkpoints": {"T": {"ans": {"probs": [0.5, 0.4, 0.1], "raw_lps": [-0.7, -0.9, -2.3]}, "path": {"p_yes": 0.5, "raw_lps": [-0.7, -0.7]}}}}],
    }
    item_abs = {
        "id": "q_abs",
        "task_type": "math",
        "gold": "5",
        "quick_tokens": 10,
        "sampled_paths": [{"n_tokens": 100, "forced_tokens": 0, "answer": "8"}],
    }
    rd_abs = {
        "id": "q_abs",
        "init_candidates": ["5", "8"],
        "t0_ans": {"cands": ["5", "8"], "probs": [0.4, 0.4, 0.2], "raw_lps": [-0.9, -0.9, -1.6]},
        "paths": [{"checkpoints": {"T": {"ans": {"cands": ["5", "8"], "probs": [0.75, 0.2, 0.05], "raw_lps": [-0.3, -1.6, -3.0]}, "path": {"p_yes": 0.8, "raw_lps": [-0.2, -1.6]}}}}],
    }
    curve = _eval_pgr_curve([item_t0, item_abs], [rd_t0, rd_abs], [1], tau_stop=0.7, tau_switch=0.2)
    assert curve["1"]["t0_exit_frac"] == 0.5
    # Only q_abs (1 of 2) is true absent recovery; q_t0 must NOT be counted!
    assert abs(curve["1"]["absent_recovery"] - 0.5) < 1e-9


def test_oof_temperature_scaling():
    items = []
    readouts = []
    for i in range(6):
        gold = "A" if i % 2 == 0 else "B"
        items.append({
            "id": f"oof_{i}",
            "task_type": "mc",
            "gold": gold,
            "quick_tokens": 0,
            "sampled_paths": [{"n_tokens": 100, "forced_tokens": 0, "answer": gold}],
        })
        lps = [-0.2, -2.0, -3.0] if gold == "A" else [-2.0, -0.2, -3.0]
        probs = [0.80, 0.14, 0.06] if gold == "A" else [0.14, 0.80, 0.06]
        readouts.append({
            "id": f"oof_{i}",
            "init_candidates": ["alpha", "beta"],
            "t0_ans": {"cands": ["alpha", "beta"], "probs": probs, "raw_lps": lps},
            "paths": [{
                "checkpoints": {
                    "T": {
                        "ans": {"cands": ["alpha", "beta"], "probs": probs, "raw_lps": lps},
                        "path": {"p_yes": 0.85, "raw_lps": [-0.16, -1.9]},
                    }
                }
            }],
        })
    curve, cal_oof, params = eval_oof_temp_scaling(items, readouts, [1], tau_stop=0.7, tau_switch=0.2)
    assert curve["1"]["acc"] == 1.0
    assert "ans_temp_a" in params and "ans_temp_b" in params
    assert cal_oof["ans_n"] == 12  # 6 items * (t0 + T)
    assert cal_oof["path_n"] == 6


def test_within_question_auroc_separates_difficulty_from_ranking():
    # Easy question (all paths high score, 3/4 correct), hard question (all low score, 1/4 correct)
    # A prompt-difficulty score gets HIGH pooled AUROC (>0.70) but 0.50 within-question AUROC!
    g_scores = [[0.9, 0.9, 0.9, 0.9], [0.1, 0.1, 0.1, 0.1]]
    g_labels = [[1, 1, 1, 0], [1, 0, 0, 0]]
    flat_s = [s for grp in g_scores for s in grp]
    flat_y = [y for grp in g_labels for y in grp]
    pooled = compute_auroc(flat_s, flat_y)
    within, n_mix = compute_within_question_auroc(g_scores, g_labels)
    assert pooled is not None and pooled > 0.70
    assert n_mix == 2
    assert within is not None and abs(within - 0.5) < 1e-9

    # Perfect within-question ranker should return 1.0
    w2, n2 = compute_within_question_auroc(
        [[0.8, 0.7, 0.2], [0.9, 0.9, 0.9]],  # second question is all-1, excluded
        [[1, 1, 0], [1, 1, 1]],
    )
    assert n2 == 1 and w2 == 1.0


def test_platt_scaling_fixes_base_rate_shift():
    # True log-odds shifted up by +2.0 (simulates ~85% train pass rate evaluated on ~50% OOD set)
    raw_logits = [1.0, 1.0, 1.0, 3.0, 3.0, 3.0] * 10
    labels = [0, 0, 0, 1, 1, 1] * 10
    a, b = fit_platt_scaling(raw_logits, labels)
    p_low = apply_platt(1.0, a, b)
    p_high = apply_platt(3.0, a, b)
    assert p_low < 0.25 and p_high > 0.75
    assert log_odds_weight(0.99) > log_odds_weight(0.90) > 0.0


def test_paired_bootstrap_ci():
    a = [1, 1, 1, 1, 1, 0, 1, 1, 1, 0]
    b = [0, 0, 0, 0, 1, 0, 1, 1, 1, 0]
    res = paired_bootstrap_ci(a, b, n_boot=1000, seed=7)
    assert abs(res["diff"] - 0.4) < 1e-9
    assert res["n10"] == 4 and res["n01"] == 0
    assert res["ci_lo"] >= 0.0 and res["ci_hi"] >= res["diff"]
    assert 0.0 < res["mcnemar_p"] < 0.15
