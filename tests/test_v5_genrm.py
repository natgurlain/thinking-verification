"""Unit tests + cross-cell & E2E verification for Run 5A (v5_genrm / qwen4_pgr_v5_dev.ipynb)."""

import ast
import builtins
import json
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from v5_genrm import (
    _path_at_cap,
    answers_equivalent_v5,
    compute_genrm_diagnostics,
    detect_repetition_loop,
    evaluate_full_dev_iso_token,
    extract_clean_answer,
    extract_forced_math_answer,
    extract_verdict_strict,
    fit_bayes_fusion_oof,
    is_close_split,
    rank_answer_clusters,
    simulate_budget_pareto,
    split_bucket_key,
    split_think_and_answer,
    strip_lhs_assignment,
)


def test_split_think_and_clean_answer():
    # Prompt already opened <think>: missing </think> => MUST return empty body (no raw CoT leak!)
    th, body, closed = split_think_and_answer("Let me compute... maybe 42", prompt_opened_think=True)
    assert not closed and body == "" and "compute" in th
    assert extract_clean_answer("maybe \\boxed{42}", "math", prompt_opened_think=True) is None

    # Closed </think> extracts cleanly and strips simple LHS variable assignment
    th2, body2, closed2 = split_think_and_answer("work</think>So \\boxed{xy = 25}", prompt_opened_think=True)
    assert closed2 and th2 == "work"
    assert extract_clean_answer("work</think>So \\boxed{xy = 25}", "math", prompt_opened_think=True) == "25"
    assert strip_lhs_assignment("m = 110") == "110"
    assert strip_lhs_assignment("a = b = 5") == "a = b = 5"


def test_detect_repetition_loop():
    normal = " ".join(f"tok{i}" for i in range(100))
    assert not detect_repetition_loop(normal)
    chunk = " ".join(f"step{i}" for i in range(12))
    looped = " ".join([chunk] * 5)
    assert detect_repetition_loop(looped, ngram=12, min_repeats=4)


def test_shared_cluster_ranking_and_close_split():
    # Tie on votes: non-truncated + higher lp_score wins consistently
    paths = [
        {"answer": "A", "finish_reason": "length", "lp_score": -0.1, "raw_text": "long a</think>\\boxed{A}"},
        {"answer": "B", "finish_reason": "stop", "lp_score": -0.3, "raw_text": "setup b " * 50 + "</think>\\boxed{B}"},
        {"answer": "A", "finish_reason": "length", "lp_score": -0.2, "raw_text": "long a2</think>\\boxed{A}"},
        {"answer": "B", "finish_reason": "stop", "lp_score": -0.8, "raw_text": "b2</think>\\boxed{B}"},
    ]
    cls = rank_answer_clusters(paths, "mc", max_chars=500, prompt_opened_think=True)
    assert len(cls) == 2
    assert cls[0].answer == "B" and cls[0].votes == 2 and cls[0].non_truncated == 1
    assert is_close_split(cls, max_margin=2)
    assert split_bucket_key(cls) == "2-2"

    # 7-1 split must NOT trigger close-split gate
    skew = [{"answer": "A", "raw_text": "ok</think>\\boxed{A}"}] * 7 + [{"answer": "B", "raw_text": "no</think>\\boxed{B}"}]
    cls_sk = rank_answer_clusters(skew, "mc", prompt_opened_think=True)
    assert not is_close_split(cls_sk, max_margin=2)
    assert split_bucket_key(cls_sk) == "7-1"


def test_simulate_budget_pareto_and_majority_lock():
    # Easy item: 8/8 agree on A (stops at k=3 via Adapt-C3, saves 62.5% tokens!)
    easy_paths = [
        {"answer": "A", "correct": 1, "n_tokens": 1000, "finish_reason": "stop", "is_loop": False, "cap_answers": {}}
        for _ in range(8)
    ]
    # Long-thinking item: 5/8 reach B only at >6K tokens; at cap=4096 forced answer is wrong C
    long_paths = []
    for i in range(8):
        ans_32 = "B" if i < 5 else "C"
        long_paths.append({
            "answer": ans_32, "correct": int(ans_32 == "B"), "n_tokens": 10000, "finish_reason": "stop", "is_loop": False,
            "cap_answers": {"4096": {"answer": "C", "correct": 0, "forced_tokens": 10}},
        })
    items = [
        {"id": "q_easy", "task_type": "mc", "gold": "A", "paths": easy_paths},
        {"id": "q_long", "task_type": "mc", "gold": "B", "paths": long_paths},
    ]
    res = simulate_budget_pareto(items, caps=(4096, 32768), k_consensus=3)
    assert res["4096"]["mv_full_acc"] == 0.5
    assert res["32768"]["mv_full_acc"] == 1.0
    assert res["32768"]["adapt_c3_lock"]["acc"] == 1.0
    assert res["32768"]["adapt_c3_lock"]["token_savings_pct"] > 5.0
    assert "8-0" in res["32768"]["split_priors"] and "5-3" in res["32768"]["split_priors"]


def test_extract_verdict_strict_and_diagnostics_and_bayes_oof():
    assert extract_verdict_strict("analysis</think>FINAL_VERDICT: \\boxed{2}", prompt_opened_think=True) == 2
    assert extract_verdict_strict("unclosed FINAL_VERDICT: \\boxed{1}", prompt_opened_think=True) is None
    assert extract_verdict_strict("ok</think>FINAL_VERDICT: \\boxed{12}", prompt_opened_think=True) is None

    # 30 close splits where GenRM strongly finds right answer (ru wins 22/30!)
    recs = []
    for i in range(30):
        ru_right = i < 22
        recs.append({
            "id": f"r{i}", "task_type": "mc", "gold": "B" if ru_right else "A",
            "mv_ans": "A", "runner_up": "B", "split_key": "5-3", "margin": 2,
            "v12": 2 if ru_right else 1, "v21": 1 if ru_right else 2,
            "tokens_genrm": 4000, "avg_trace_tok": 2000,
        })
    diag = compute_genrm_diagnostics(recs)
    assert diag["valid_pair_rate"] == 1.0
    assert diag["p_j"] == 1.0 and diag["pos_bias_b"] == 0.0 and diag["m_equiv_mv"] == 2.0

    fit = fit_bayes_fusion_oof(recs, {"5-3": {"n": 40, "acc": 0.65}}, n_folds=5, seed=42)
    assert fit["verdict"] == "GO"
    assert fit["oof_acc"] > fit["mv_acc"]


def test_path_at_cap_preserves_rescued_max_cap_and_per_cap_loop():
    # Rescued 32K trace: raw_tokens=32768, forced_tokens=5, n_tokens=32773
    rescued = {
        "answer": "B",
        "correct": 1,
        "raw_tokens": 32768,
        "forced_tokens": 5,
        "n_tokens": 32773,
        "finish_reason": "length",
        "is_loop": True,
        "raw_text": "loop " * 100,
        "cap_answers": {
            "4096": {"answer": "C", "correct": 0, "forced_tokens": 4, "is_loop": False},
        },
    }
    p32 = _path_at_cap(rescued, 32768)
    assert p32["answer"] == "B" and p32["n_tokens"] == 32773 and p32["is_loop"] is True
    p4 = _path_at_cap(rescued, 4096)
    assert p4["answer"] == "C" and p4["n_tokens"] == 4100 and p4["is_loop"] is False

    par = simulate_budget_pareto([{"id": "q1", "task_type": "mc", "gold": "B", "paths": [rescued]}], caps=(4096, 32768), k_consensus=1)
    assert par["4096"]["loop_frac"] == 0.0 and par["4096"]["mv_full_acc"] == 0.0
    assert par["32768"]["loop_frac"] == 1.0 and par["32768"]["mv_full_acc"] == 1.0


def test_forced_math_braced_latex_and_unbalanced_boxed():
    # Unbalanced \boxed{\frac{3 must return None so _force_extract runs
    assert extract_clean_answer("work</think>\\boxed{\\frac{3", "math", prompt_opened_think=True) is None
    # Balanced \boxed{\frac{3}{4}} extracts properly
    assert extract_clean_answer("work</think>\\boxed{\\frac{3}{4}}", "math", prompt_opened_think=True) == "\\frac{3}{4}"
    # Forced completion after "\boxed{" preserves nested braces
    assert extract_forced_math_answer("\\frac{3}{4}}") == "\\frac{3}{4}"
    assert extract_forced_math_answer("x = \\frac{1}{2}}") == "\\frac{1}{2}"
    assert extract_forced_math_answer("42") == "42"
    # Truncated braced completion fails closed to None
    assert extract_forced_math_answer("\\frac{3") is None


def test_empty_close_splits_no_keyerror_and_zero_variance_rho():
    diag0 = compute_genrm_diagnostics([])
    assert diag0["n"] == 0 and diag0["forced_close_rate"] == 0.0 and diag0["mixed_pairs"] == 0
    fit0 = fit_bayes_fusion_oof([])
    assert fit0["n"] == 0 and fit0["verdict"] == "NO_GO" and fit0["ci_vs_mv"]["mcnemar_p"] == 1.0

    # 100%-correct GenRM (zero variance) => rho must be None (undefined), NOT 0.0
    recs = [
        {"id": f"z{i}", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B",
         "split_key": "4-4", "margin": 0, "v12": 2, "v21": 1, "tokens_genrm": 1000, "avg_trace_tok": 1000}
        for i in range(10)
    ]
    d = compute_genrm_diagnostics(recs)
    assert d["p_j"] == 1.0 and d["rho"] is None


def test_bayes_fusion_no_sig0_overturn_and_infold_cv():
    # Exact tie where GenRM disagrees / parses None (sig == 0) MUST NEVER overturn MV
    recs_tie = [
        {"id": f"t{i}", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B",
         "split_key": "4-4", "margin": 0, "v12": 2, "v21": 2, "tokens_genrm": 1000, "avg_trace_tok": 1000}
        for i in range(20)
    ]
    fit_tie = fit_bayes_fusion_oof(recs_tie, split_priors={"4-4": {"n": 100, "acc": 0.01}}, n_folds=5, seed=42)
    assert fit_tie["oof_acc"] == 0.0 and fit_tie["verdict"] == "NO_GO"

    # Strong GenRM accuracy BUT valid_pair_rate < 0.85 MUST force NO_GO
    recs_bad_valid = []
    for i in range(30):
        invalid = i < 6  # 24/30 = 0.80 < 0.85
        recs_bad_valid.append({
            "id": f"bv{i}", "task_type": "mc", "gold": "B", "mv_ans": "A", "runner_up": "B",
            "split_key": "4-4", "margin": 0,
            "v12": None if invalid else 2, "v21": None if invalid else 1,
            "tokens_genrm": 1000, "avg_trace_tok": 1000,
        })
    fit_bv = fit_bayes_fusion_oof(recs_bad_valid, n_folds=5, seed=42)
    assert fit_bv["valid_pair_rate"] == 24 / 30
    assert fit_bv["verdict"] == "NO_GO"
    assert any("valid_pair_rate" in g for g in fit_bv["gate_reasons"])


def test_cell3_parity_with_v5_genrm():
    nb_path = Path(__file__).resolve().parents[1] / "qwen4_pgr_v5_dev.ipynb"
    assert nb_path.exists(), f"Missing generated notebook: {nb_path}"
    nb = json.loads(nb_path.read_text())
    ns = {}
    exec("".join(nb["cells"][3]["source"]), ns)

    # Check equivalence, extraction, forced math, _path_at_cap, diagnostics, and fusion parity
    for a, b, tt in [("xy = 5", "5", "math"), ("a", "A", "mc"), ("\\frac{2}{4}", "0.5", "math"), ("A", None, "mc")]:
        assert ns["answers_equivalent"](a, b, tt) == answers_equivalent_v5(a, b, tt)
    for txt in ("work</think>\\boxed{\\frac{3", "work</think>\\boxed{\\frac{3}{4}}", "unclosed \\boxed{42}"):
        assert ns["extract_clean_answer"](txt, "math", prompt_opened_think=True) == extract_clean_answer(txt, "math", prompt_opened_think=True)
    for ft in ("\\frac{3}{4}}", "x = \\frac{1}{2}}", "42", "\\frac{3"):
        assert ns["extract_forced_math_answer"](ft) == extract_forced_math_answer(ft)
    assert ns["compute_genrm_diagnostics"]([]) == compute_genrm_diagnostics([])
    assert ns["fit_bayes_fusion_oof"]([]) == fit_bayes_fusion_oof([])

    rescued = {"answer": "B", "correct": 1, "raw_tokens": 32768, "forced_tokens": 5, "n_tokens": 32773, "finish_reason": "length", "is_loop": True, "raw_text": "x", "cap_answers": {"4096": {"answer": "C", "correct": 0, "forced_tokens": 4, "is_loop": False}}}
    assert ns["_path_at_cap"](rescued, 32768) == _path_at_cap(rescued, 32768)
    assert ns["_path_at_cap"](rescued, 4096) == _path_at_cap(rescued, 4096)
    items = [{"id": "q1", "task_type": "mc", "gold": "B", "paths": [rescued]}]
    assert ns["simulate_budget_pareto"](items, (4096, 32768), 1) == simulate_budget_pareto(items, (4096, 32768), 1)
    assert ns["evaluate_full_dev_iso_token"](items, [], {}, 32768) == evaluate_full_dev_iso_token(items, [], {}, 32768)


def test_v5_notebook_symbols_and_e2e_dry_run():
    nb_path = Path(__file__).resolve().parents[1] / "qwen4_pgr_v5_dev.ipynb"
    assert nb_path.exists(), f"Missing generated notebook: {nb_path}"
    nb = json.loads(nb_path.read_text())

    # 1) Cross-cell undefined-name audit across all code cells
    defined = set(dir(builtins))
    for ci, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        tree = ast.parse(src, filename=f"cell_{ci}")
        cell_defs = set()

        def _collect(node):
            if isinstance(node, ast.Name):
                cell_defs.add(node.id)
            elif isinstance(node, (ast.Tuple, ast.List)):
                for e in node.elts:
                    _collect(e)
            elif isinstance(node, ast.Starred):
                _collect(node.value)

        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    cell_defs.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                cell_defs.add(node.name)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                        cell_defs.add(a.arg)
                    if node.args.vararg:
                        cell_defs.add(node.args.vararg.arg)
                    if node.args.kwarg:
                        cell_defs.add(node.args.kwarg.arg)
            elif isinstance(node, ast.Lambda):
                for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                    cell_defs.add(a.arg)
                if node.args.vararg:
                    cell_defs.add(node.args.vararg.arg)
                if node.args.kwarg:
                    cell_defs.add(node.args.kwarg.arg)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    _collect(t)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                _collect(node.target)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                _collect(node.target)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars:
                        _collect(item.optional_vars)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                cell_defs.add(node.name)
            elif isinstance(node, ast.NamedExpr):
                _collect(node.target)

        missing = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in (defined | cell_defs)
        }
        assert not missing, f"Undefined names in v5 cell {ci} ({cell.get('id')}): {sorted(missing)}"
        defined |= cell_defs

    # 2) Mock E2E execution of Cells 3, 6, 7, 8
    with tempfile.TemporaryDirectory() as td:
        workdir = Path(td) / "work"
        workdir.mkdir()

        class _FakeTok:
            def encode(self, text, add_special_tokens=False):
                return text.split()
            def decode(self, ids, skip_special_tokens=False):
                return " ".join(ids)

        ns = {
            "IN_COLAB": False, "BASE_DIR": td, "WORKDIR": str(workdir),
            "GPU_NAME": "Mock G4", "PROFILE_NAME": "mock", "MODEL_ID": "mock",
            "USE_VLLM": True, "K_SAMPLES": 4, "CAPS": (16, 32),
            "MAX_THINK_TOKENS": 32, "GENRM_MAX_TOKENS": 32,
            "TEMPERATURE": 0.6, "TOP_P": 0.95, "TOP_K": 20,
            "VLLM_CONCURRENCY": 2, "CLOSE_SPLIT_MARGIN": 2,
            "PROMPT_HAS_OPEN_THINK": True, "tok": _FakeTok(),
            "PATHS_FILE": str(workdir / "v5_dev_paths.jsonl"),
            "PATHS_META_FILE": str(workdir / "v5_dev_paths_meta.jsonl"),
            "GENRM_FILE": str(workdir / "v5_dev_genrm.jsonl"),
            "METRICS_FILE": str(workdir / "v5_dev_metrics.json"),
            "LOCKED_PARAMS_FILE": str(workdir / "v5_dev_locked_params.json"),
            "sync_to_drive": lambda p: None, "_stop_vllm": lambda: None,
            "cfg": {"gpu": "Mock G4"},
        }
        exec("".join(nb["cells"][3]["source"]), ns)
        ns["dev_items"] = [
            {"id": "sg_0", "benchmark": "supergpqa_hard", "task_type": "mc", "question": "Unanimous Q", "options": ["x", "y", "z", "w"], "gold": "B"},
            {"id": "sg_1", "benchmark": "supergpqa_hard", "task_type": "mc", "question": "Close Q", "options": ["x", "y", "z", "w"], "gold": "B"},
            {"id": "math_0", "benchmark": "math_l5", "task_type": "math", "question": "Compute 2+3", "options": [], "gold": "5"},
        ]

        # Directly verify Cell 5 _trim_prompt_preserving_suffix keeps forced_suffix verbatim on 40K-token prompt
        c5_src = "".join(nb["cells"][5]["source"])
        c5_tree = ast.parse(c5_src)
        trim_fn_node = next(n for n in c5_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_trim_prompt_preserving_suffix")
        trim_ns = {"tok": _FakeTok()}
        exec(compile(ast.Module(body=[trim_fn_node], type_ignores=[]), "cell5_trim", "exec"), trim_ns)
        fsuf_test = "\n</think>\nBased on the analysis above, FINAL_VERDICT: \\boxed{"
        long_pref = " ".join(f"w{i}" for i in range(40000))
        pids_t, rend_t = trim_ns["_trim_prompt_preserving_suffix"]("USER PROMPT", long_pref, fsuf_test, max_ctx=36864, reserve=256)
        assert len(pids_t) <= 36864 - 256
        assert rend_t.endswith(fsuf_test)

        seen_diff_prompts = []
        seen_probe_calls = []
        def _mock_gen(prompt, *, thinking=True, assistant_prefix="", forced_suffix="", n=1, temperature=0.6, top_p=0.95, top_k=20, max_tokens=32, logprobs=False, verdict_logprobs=False, stop=None):
            def _mk(txt, nt=None):
                toks = nt if nt is not None else max(3, len(txt.split()))
                return {"text": txt, "finish_reason": "stop", "n_tokens": toks, "token_lps": [-0.1]*min(toks, 4) if logprobs else [], "lp_feats": [-0.1, 0.05, -0.2, -0.3, -0.4, 2.0, 1.0, 0.0, 0.0] if logprobs else [], "top_lps": [{"1": -0.2, "2": -1.5}] if verdict_logprobs else []}
            if verdict_logprobs and max_tokens == 1:
                seen_probe_calls.append(forced_suffix)
                return [_mk("1", 1)]
            if forced_suffix.endswith("\\boxed{") and "FINAL_VERDICT" not in forced_suffix:
                return [_mk("\\frac{3}{4}}" if "Compute 2+3" in prompt else "B}")]
            if "separating the two answers" in prompt:
                seen_diff_prompts.append(prompt)
                return [_mk("<think>internal</think>Disputed step: sign of the cross term.")]
            if "FINAL_VERDICT" in prompt:
                c1_blk = prompt.split("### Candidate 1:")[1].split("### Candidate 2:")[0]
                pick = "1" if ("`B`" in c1_blk or "`5`" in c1_blk) else "2"
                return [_mk(f"checked</think>FINAL_VERDICT: \\boxed{{{pick}}}")]
            if "Close Q" in prompt:
                return [_mk("w1</think>\\boxed{A}", 20), _mk("w2</think>\\boxed{A}", 20), _mk("r1</think>\\boxed{B}", 12), _mk("r2</think>\\boxed{B}", 12)][:n]
            if "Compute 2+3" in prompt:
                return [_mk("s</think>\\boxed{m = 5}", 10) for _ in range(n)]
            return [_mk("u</think>\\boxed{B}", 8) for _ in range(n)]

        ns["generate_one"] = _mock_gen
        exec("".join(nb["cells"][6]["source"]), ns)
        exec("".join(nb["cells"][7]["source"]), ns)
        assert seen_diff_prompts, "Expected Diff-GenRM extraction prompt to run"
        for dp in seen_diff_prompts:
            assert "### Answer A" not in dp and "### Answer B" not in dp
            assert "### Solution giving `" in dp
        assert seen_probe_calls, "Expected 1-token prefix-cached verdict log-odds probe to run on natural verdicts"
        assert all(r["full"]["logodds_12_ru"] is not None for r in ns["gm_rows"])
        assert all(r["diff"]["logodds_12_ru"] is not None for r in ns["gm_rows"])
        assert ns["ISO_TOKEN_SUMMARY"] and "full" in ns["ISO_TOKEN_SUMMARY"] and "diff" in ns["ISO_TOKEN_SUMMARY"]

        injected_mpl = False
        if "matplotlib" not in sys.modules:
            try:
                import matplotlib  # noqa: F401
            except ImportError:
                injected_mpl = True
                m_mpl = types.ModuleType("matplotlib")
                m_mpl.use = lambda *a, **k: None
                m_plt = types.ModuleType("matplotlib.pyplot")
                class _Ax:
                    def plot(self, *a, **k): pass
                    def bar(self, *a, **k): pass
                    def set_title(self, *a, **k): pass
                    def set_ylabel(self, *a, **k): pass
                    def set_xlabel(self, *a, **k): pass
                    def set_ylim(self, *a, **k): pass
                    def tick_params(self, *a, **k): pass
                    def legend(self, *a, **k): pass
                    def text(self, *a, **k): pass
                m_plt.subplots = lambda *a, **k: (object(), [_Ax(), _Ax(), _Ax()])
                m_plt.tight_layout = lambda: None
                m_plt.savefig = lambda p, **k: Path(p).write_bytes(b"PNG")
                m_plt.close = lambda *a: None
                sys.modules["matplotlib"] = m_mpl
                sys.modules["matplotlib.pyplot"] = m_plt
        try:
            exec("".join(nb["cells"][8]["source"]), ns)
        finally:
            if injected_mpl:
                sys.modules.pop("matplotlib", None)
                sys.modules.pop("matplotlib.pyplot", None)

        assert Path(ns["METRICS_FILE"]).exists()
        assert Path(ns["LOCKED_PARAMS_FILE"]).exists()
        assert Path(ns["PATHS_META_FILE"]).exists()
        assert (Path(td) / "qwen4_pgr_v5_dev_results.zip").exists()


if __name__ == "__main__":
    _ran = 0
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            _ran += 1
    assert _ran >= 6, f"Expected >= 6 tests in test_v5_genrm.py, ran {_ran}"
    print(f"ALL v5_genrm TESTS PASSED ({_ran} suites)")
