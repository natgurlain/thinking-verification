"""Unit tests for Step-2 Qwen4-Active-PGR (v4) utilities across all 3 tracks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from active_pgr import (
    SmokeStatus,
    aggregate_symmetric_verdict,
    compute_lp_telemetry,
    extract_prosecutor_verdict,
    normalize_healthbench_rows,
    paired_bootstrap_continuous,
    parse_rubric_grade,
    parse_smoke_tests,
    run_python_verifier_sandbox,
    run_smoke_probe_sandbox,
    sanitize_smoke_matrix,
    score_healthbench_item,
    select_efir_candidate,
    select_top2_candidates,
    simulate_adaptive_stopping,
)


def test_select_top2_candidates_and_truncation():
    # Fewer than 2 distinct answers returns None
    assert select_top2_candidates([{"answer": "A", "raw_text": "x"}, {"answer": "A", "raw_text": "y"}], "mc") is None
    paths = [
        {"answer": "B", "raw_text": "<think>long err</think>\\boxed{B}", "finish_reason": "length", "lp_score": -0.1},
        {"answer": "B", "raw_text": "<think>clean b</think>Answer is \\boxed{B}", "finish_reason": "stop", "lp_score": -0.5},
        {"answer": "B", "raw_text": "<think>b3</think>\\boxed{B}", "finish_reason": "stop", "lp_score": -0.8},
        {"answer": "A", "raw_text": "<think>a1</think>\\boxed{A}", "finish_reason": "stop", "lp_score": -0.4},
        {"answer": "A", "raw_text": "<think>a2</think>\\boxed{A}", "finish_reason": "stop", "lp_score": -0.9},
        {"answer": "C", "raw_text": "<think>c1</think>\\boxed{C}", "finish_reason": "stop", "lp_score": -0.2},
    ]
    top2 = select_top2_candidates(paths, "mc", max_chars=400)
    assert top2 is not None
    c1, c2 = top2
    assert c1.answer == "B" and c1.votes == 3 and c1.rep_index == 1  # non-truncated beats truncated
    assert c2.answer == "A" and c2.votes == 2 and c2.rep_index == 3  # higher lp_score wins


def test_adaptive_stopping_consensus_and_oof_conf():
    items = []
    for i in range(20):
        easy = i < 12
        feats_good = [0.05, 0.1, -0.05, -0.1, -0.2, 4.0, 2.0, 0.0, 0.0]
        feats_bad = [-1.5, 0.8, -2.5, -3.0, -4.0, 6.0, 2.0, 2.0, 1.0]
        if easy:
            paths = [{"answer": "A", "correct": True, "n_tokens": 100, "lp_feats": feats_good} for _ in range(6)]
        else:
            paths = [
                {"answer": "A", "correct": False, "n_tokens": 200, "lp_feats": feats_bad},
                {"answer": "A", "correct": False, "n_tokens": 200, "lp_feats": feats_bad},
                {"answer": "B", "correct": True, "n_tokens": 200, "lp_feats": feats_good},
                {"answer": "B", "correct": True, "n_tokens": 200, "lp_feats": feats_good},
                {"answer": "B", "correct": True, "n_tokens": 200, "lp_feats": feats_good},
                {"answer": "B", "correct": True, "n_tokens": 200, "lp_feats": feats_good},
            ]
        items.append({"id": f"q{i}", "task_type": "mc", "gold": "A" if easy else "B", "paths": paths})

    res = simulate_adaptive_stopping(items, k_consensus=3, min_k_conf=2, target_precision=0.95)
    assert res["mv_full"]["acc"] == 1.0
    assert res["consensus_3"]["acc"] == 1.0
    assert res["consensus_3"]["token_savings_pct"] > 20.0
    assert res["oof_conf_k2"]["k2_stop_frac"] > 0.0
    assert res["oof_conf_k2"]["token_savings_pct"] > res["consensus_3"]["token_savings_pct"]


def test_prosecutor_verdict_and_symmetric_aggregation():
    assert extract_prosecutor_verdict("Analysis...\nFINAL_VERDICT: \\boxed{2}") == 2
    assert extract_prosecutor_verdict("<think>hmm 2</think>Final check: \\boxed{1}") == 1
    assert extract_prosecutor_verdict("No verdict here") is None
    # Truncated <think> trace must NEVER hallucinate a verdict
    assert extract_prosecutor_verdict("<think>maybe \\boxed{2} or FINAL_VERDICT: \\boxed{1}") is None
    # Multi-digit number must NOT match prefix '1'
    assert extract_prosecutor_verdict("FINAL_VERDICT: \\boxed{12}") is None
    assert extract_prosecutor_verdict("FINAL_VERDICT: 12") is None

    # Both orders agree on runner-up ("C") => overturn
    assert aggregate_symmetric_verdict("A", "C", 2, 1) == ("C", "overturned")
    # Both orders agree on MV ("A") => confirm
    assert aggregate_symmetric_verdict("A", "C", 1, 2) == ("A", "confirmed_mv")
    # Orders disagree (position bias) => fallback to MV
    assert aggregate_symmetric_verdict("A", "C", 1, 1) == ("A", "position_bias_fallback")
    assert aggregate_symmetric_verdict("A", "C", 2, 2) == ("A", "position_bias_fallback")
    # Parse failure => fallback to MV
    assert aggregate_symmetric_verdict("A", "C", None, 1) == ("A", "position_bias_fallback")


def test_python_verifier_sandbox_and_timeout():
    ok, out = run_python_verifier_sandbox("import sympy as sp\nprint(sp.factor(sp.Symbol('x')**2 - 1))", timeout=5.0)
    assert ok and "(x - 1)*(x + 1)" in out

    ok_syn, out_syn = run_python_verifier_sandbox("def broken(:", timeout=3.0)
    assert not ok_syn and "SyntaxError" in out_syn

    ok_to, out_to = run_python_verifier_sandbox("import time\ntime.sleep(10)", timeout=0.6)
    assert not ok_to and "TimeoutExpired" in out_to


def test_smoke_parse_exec_and_sanitize():
    raw = """```python
# --- SMOKE 1 ---
assert add_nums(2, 3) == 5
# --- SMOKE 2 ---
assert add_nums(1, 1) == 999
# --- SMOKE 3 ---
unknown_helper_xyz()
```"""
    snips = parse_smoke_tests(raw, max_tests=3)
    assert len(snips) == 3

    good_code = "def add_nums(a, b):\n    return a + b\n"
    buggy_code = "def add_nums(a, b):\n    return a / 0\n"
    r_good = run_smoke_probe_sandbox(good_code, snips, timeout=4.0)
    r_buggy = run_smoke_probe_sandbox(buggy_code, snips, timeout=4.0)

    assert r_good["statuses"][0] == SmokeStatus.PASS.value
    assert r_good["statuses"][1] == SmokeStatus.ASSERT_FAIL.value
    assert r_good["statuses"][2] == SmokeStatus.CRASH_HARNESS.value

    assert r_buggy["statuses"][0] == SmokeStatus.CRASH_CANDIDATE.value
    assert r_buggy["statuses"][1] == SmokeStatus.CRASH_CANDIDATE.value
    assert r_buggy["statuses"][2] == SmokeStatus.CRASH_HARNESS.value

    # Synthetic matrix where test 1 is over-specified ASSERT_FAIL for ALL, test 2 is CRASH_HARNESS for ALL
    synth = [
        {"syntax_ok": True, "statuses": ["PASS", "ASSERT_FAIL", "CRASH_HARNESS"]},
        {"syntax_ok": True, "statuses": ["CRASH_CANDIDATE", "ASSERT_FAIL", "CRASH_HARNESS"]},
    ]
    assert sanitize_smoke_matrix(synth) == [0]

    # EFIR selection prefers valid_pass > -cand_crash > lp_score
    cands = [
        {"smoke": {"syntax_ok": False, "statuses": ["SYNTAX_ERROR"]}, "lp_score": 0.0},
        {"smoke": {"syntax_ok": True, "statuses": ["CRASH_CANDIDATE"]}, "lp_score": -0.1},
        {"smoke": {"syntax_ok": True, "statuses": ["PASS"]}, "lp_score": -0.8},
    ]
    assert select_efir_candidate(cands, [0]) == 2


def test_smoke_probe_timeout_cleanup():
    snips = ["spin_forever()"]
    code = "import time\ndef spin_forever():\n    time.sleep(10)\n"
    res = run_smoke_probe_sandbox(code, snips, timeout=0.6)
    assert res["statuses"] == [SmokeStatus.TIMEOUT.value]


def test_pro_review_regressions_smoke_and_sandbox():
    # 1) `def smoke_1():` fallback must actually invoke smoke_1()
    raw_fn = """```python
def smoke_1():
    assert boom() == 1
def smoke_2():
    assert boom() == 2
```"""
    fn_snips = parse_smoke_tests(raw_fn, max_tests=3)
    assert len(fn_snips) == 2
    r_fn = run_smoke_probe_sandbox("def boom():\n    return 1 / 0\n", fn_snips, timeout=4.0)
    assert r_fn["statuses"] == [SmokeStatus.CRASH_CANDIDATE.value, SmokeStatus.CRASH_CANDIDATE.value]

    # 2) Shared preamble imports before # --- SMOKE 1 --- preserved and don't consume slot
    raw_pre = """```python
import math
# --- SMOKE 1 ---
assert math.isclose(solve(4), 2.0)
# --- SMOKE 2 ---
assert math.isclose(solve(9), 3.0)
# --- SMOKE 3 ---
assert math.isclose(solve(16), 4.0)
```"""
    pre_snips = parse_smoke_tests(raw_pre, max_tests=3)
    assert len(pre_snips) == 3
    r_pre = run_smoke_probe_sandbox("def solve(x):\n    return x ** 0.5\n", pre_snips, timeout=4.0)
    assert r_pre["statuses"] == [SmokeStatus.PASS.value] * 3

    # 3) `from __future__ import annotations` must work in both smoke & python verifier sandboxes
    future_code = "from __future__ import annotations\ndef greet() -> str:\n    return 'hi'\n"
    assert run_smoke_probe_sandbox(future_code, ["assert greet() == 'hi'"], timeout=4.0)["statuses"] == [SmokeStatus.PASS.value]
    ok_fut, out_fut = run_python_verifier_sandbox("from __future__ import annotations\nprint('ok_future')", timeout=4.0)
    assert ok_fut and "ok_future" in out_fut

    # 4) Multiline triple-quoted strings must NOT be corrupted by re-indentation
    ml_snip = "msg = '''line1\nline2'''\nassert msg == 'line1\\nline2'"
    assert run_smoke_probe_sandbox("x = 1\n", [ml_snip], timeout=4.0)["statuses"] == [SmokeStatus.PASS.value]

    # 5) >800-char traceback classified BEFORE truncation (still CRASH_CANDIDATE!)
    deep_code = "def deep(n):\n    if n == 0:\n        raise ValueError('boom')\n    return deep(n - 1)\n"
    r_deep = run_smoke_probe_sandbox(deep_code, ["deep(30)"], timeout=4.0, max_tb_chars=400)
    assert r_deep["statuses"] == [SmokeStatus.CRASH_CANDIDATE.value]

    # 6) Candidate defining `json`/`open`/`type` must NOT break harness
    shadow_code = "json = 123\nopen = 456\ntype = 789\ndef f():\n    return 42\n"
    r_sh = run_smoke_probe_sandbox(shadow_code, ["assert f() == 42"], timeout=4.0)
    assert r_sh["statuses"] == [SmokeStatus.PASS.value]

    # 7) Internal `assert` inside candidate.py => CRASH_CANDIDATE (not ASSERT_FAIL)
    inner_assert = "def check(x):\n    assert x > 0\n    return x\n"
    assert run_smoke_probe_sandbox(inner_assert, ["check(-1)"], timeout=4.0)["statuses"] == [SmokeStatus.CRASH_CANDIDATE.value]

    # 8) Scrubbed sandbox env must NOT leak secret tokens
    import os
    os.environ["HF_TOKEN"] = "hf_secret_sentinel"
    try:
        ok_env, out_env = run_python_verifier_sandbox("import os\nprint(os.environ.get('HF_TOKEN', 'CLEAN'))", timeout=4.0)
        assert ok_env and out_env == "CLEAN"
    finally:
        os.environ.pop("HF_TOKEN", None)


def test_parse_rubric_grade_edge_cases():
    assert parse_rubric_grade("{'evidence': 'missing ECG', 'met': False}") is False
    assert parse_rubric_grade('{"met": false, "evidence": "patient met criteria for sepsis but no abx given"}') is False
    # Truncated before "met" field, prose contains "met" => MUST return None (not True!)
    assert parse_rubric_grade('{"evidence": "patient met criteria for') is None
    # Nested braces inside evidence
    assert parse_rubric_grade('{"met": true, "evidence": "noted {range 1-2}"}') is True
    # Truncated <think> => None
    assert parse_rubric_grade('<think>{"met": true}') is None
    # Explicit anchored verdict line
    assert parse_rubric_grade("Reasoning...\nVERDICT: NOT_MET") is False
    assert parse_rubric_grade("Reasoning...\nVERDICT: MET") is True


def test_normalize_string_checklist_and_notebook_e2e():
    import ast, builtins, json, tempfile, types

    wb_rows = [{
        "conversation_input": [{"role": "user", "content": "Explain PCA cleanly."}],
        "checklist": "- Define variance\n- Explain eigenvectors\n1. Mention centering\n2. Give short example\n",
    }]
    norm = normalize_healthbench_rows(wb_rows, max_n=5, seed=0)
    assert len(norm) == 1 and len(norm[0]["rubric_items"]) == 4
    assert norm[0]["rubric_items"][0]["criterion_text"] == "Define variance"

    nb_path = Path(__file__).resolve().parents[1] / "qwen4_pgr_v4_active.ipynb"
    if not nb_path.exists():
        return
    nb = json.loads(nb_path.read_text())

    # 1) Cross-cell undefined-name audit across all 9 code cells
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
        assert not missing, f"Undefined names in cell {ci} ({cell.get('id')}): {sorted(missing)}"
        defined |= cell_defs

    # 2) Full E2E mock dry-run of Cells 3, 6, 7, 8, and 9 (with stubbed matplotlib if absent)
    with tempfile.TemporaryDirectory() as td:
        workdir = Path(td) / "work"
        workdir.mkdir()
        ns = {
            "IN_COLAB": False, "BASE_DIR": td, "WORKDIR": str(workdir),
            "GPU_NAME": "Mock G4", "GPU_VRAM_GB": 95.0, "GPU_CC": (12, 0),
            "MODEL_ID": "mock", "USE_VLLM": True,
            "RUN_TRACK1_REASONING": True, "RUN_TRACK2_CODE": True, "RUN_TRACK3_OPEN": True,
            "SYNC_TO_DRIVE": False, "K_REASONING": 4, "K_CODE": 3, "R_REPAIR": 2, "M_DRAFTS": 3,
            "MAX_THINK_TOKENS": 1024, "TEMPERATURE": 0.6, "TOP_P": 0.95, "TOP_K": 20,
            "VLLM_CONCURRENCY": 2, "GRADE_CONCURRENCY": 2,
            "TRACK1_PATHS_FILE": str(workdir / "t1.jsonl"),
            "TRACK1_PROSEC_FILE": str(workdir / "t1p.jsonl"),
            "TRACK2_INIT_FILE": str(workdir / "t2i.jsonl"),
            "TRACK2_EFIR_FILE": str(workdir / "t2e.jsonl"),
            "TRACK3_GEN_FILE": str(workdir / "t3g.jsonl"),
            "TRACK3_GRADES_FILE": str(workdir / "t3gr.jsonl"),
            "TRACK3_PAIR_FILE": str(workdir / "t3pw.jsonl"),
            "FINAL_METRICS_FILE": str(workdir / "v4_metrics.json"),
            "HB_RESPONSES_FILE": str(workdir / "hb_resp.jsonl"),
            "HEALTH_SOURCE": "healthbench_hard",
            "sync_to_drive": lambda p: None, "_stop_vllm": lambda: None,
            "cfg": {"gpu": "Mock G4"},
        }
        exec("".join(nb["cells"][3]["source"]), ns)
        ns["track1_items"] = [
            {"id": "gpqa_0", "benchmark": "gpqa_diamond", "task_type": "mc", "question": "2+2?", "options": ["3", "4", "5", "6"], "gold": "B"},
            {"id": "gpqa_1", "benchmark": "gpqa_diamond", "task_type": "mc", "question": "Disagree Q", "options": ["wrong", "right", "x", "y"], "gold": "B"},
            {"id": "aime24_0", "benchmark": "aime24_25", "task_type": "math", "question": "Compute 6*7", "options": [], "gold": "42"},
        ]
        ns["bigcode_eval"] = [
            {"id": "bcb_0", "benchmark": "bigcodebench", "task_type": "code", "question": "Write task_func(x)->x*2", "options": [], "gold": "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(task_func(3), 6)\n"},
            {"id": "bcb_1", "benchmark": "bigcodebench", "task_type": "code", "question": "Write task_func(x)->x+10 (syntax)", "options": [], "gold": "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(task_func(5), 15)\n"},
        ]
        ns["health_eval"] = [{
            "id": "hb_0", "specialty": "cardiology", "prompt": "USER: Chest pain.",
            "rubric_items": [
                {"criterion_text": "ECG", "points": 5}, {"criterion_text": "Troponin", "points": 4},
                {"criterion_text": "ACS", "points": 3}, {"criterion_text": "Ignore red flags", "points": -5},
            ],
        }]

        def _mock_gen(prompt, *, thinking=True, assistant_prefix="", n=1, temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096, logprobs=False, stop=None):
            def _mk(txt):
                return {"text": txt, "finish_reason": "stop", "n_tokens": max(5, len(txt.split())), "token_lps": [-0.1]*5 if logprobs else [], "lp_feats": [-0.1, 0.05, -0.2, -0.3, -0.4, 3.0, 2.0, 0.0, 0.0] if logprobs else []}
            if assistant_prefix.endswith("</think>\n"):
                return [_mk("Immediate ECG and serial troponins for suspected ACS.")]
            if "FINAL_VERDICT" in prompt:
                c1_blk = prompt.split("### Candidate 1:")[1].split("### Candidate 2:")[0]
                want_1 = ("`B`" in c1_blk) or ("`42`" in c1_blk)
                return [_mk("<think>ok</think>FINAL_VERDICT: \\boxed{1}" if want_1 else "<think>ok</think>FINAL_VERDICT: \\boxed{2}")]
            if "NO_CALC_NEEDED" in prompt:
                return [_mk("```python\nprint(6 * 7)\n```") if "6*7" in prompt else _mk("NO_CALC_NEEDED")]
            if "SMOKE 1" in prompt:
                return [_mk("```python\n# --- SMOKE 1 ---\nassert task_func(2) == 4\n# --- SMOKE 2 ---\nassert task_func(0) == 0\n```")]
            if "Smoke Check Failure Feedback" in prompt:
                return [_mk("<think>fix</think>```python\nfrom __future__ import annotations\ndef task_func(x: int) -> int:\n    return x + 10\n```") if "x+10" in prompt else _mk("<think>fix</think>```python\ndef task_func(x):\n    return x * 2\n```")]
            if "Complete the following Python task" in prompt:
                if "x+10" in prompt:
                    return [_mk("<think>err</think>```python\ndef task_func(x:\n    return x\n```") for _ in range(n)]
                return [_mk("<think>bug</think>```python\ndef task_func(x):\n    return x / 0\n```") for _ in range(n)]
            if "6-to-8 item quality checklist" in prompt:
                return [_mk("1. ECG\n2. Troponin")]
            if "BEST_DRAFT" in prompt:
                return [_mk("BEST_DRAFT: \\boxed{1}")]
            if "STRICT LENGTH CONSTRAINT" in prompt:
                return [_mk("<think>still thinking without close tag")]
            if "expert rubric grader" in prompt:
                return [_mk('{"met": false, "evidence": "safe"}') if "Ignore" in prompt else _mk('{"met": true, "evidence": "done"}')]
            if "WINNER:" in prompt:
                return [_mk("WINNER: \\boxed{B}")]
            if "Chest pain" in prompt:
                return [_mk("<think>clin</think>Get ECG and troponin for ACS.") for _ in range(n)]
            if "Disagree Q" in prompt:
                return [_mk("<think>a</think>\\boxed{A}"), _mk("<think>a</think>\\boxed{A}"), _mk("<think>b</think>\\boxed{B}"), _mk("<think>a</think>\\boxed{A}")][:n]
            if "6*7" in prompt:
                return [_mk("<think>w</think>\\boxed{41}"), _mk("<think>w</think>\\boxed{41}"), _mk("<think>r</think>\\boxed{42}"), _mk("<think>w</think>\\boxed{41}")][:n]
            return [_mk("<think>ok</think>\\boxed{B}") for _ in range(n)]

        ns["generate_one"] = _mock_gen
        ns["generate_batch"] = lambda reqs, max_workers, label="B": {r["key"]: _mock_gen(r["prompt"], **r["kw"]) for r in reqs}

        for ci in (6, 7, 8):
            exec("".join(nb["cells"][ci]["source"]), ns)

        assert ns["TRACK1_SUMMARY"]["gpqa_diamond"]["prosecutor_text"]["acc"] == 1.0
        assert ns["TRACK1_SUMMARY"]["aime24_25"]["prosecutor_python"]["acc"] == 1.0
        assert ns["TRACK1_SUMMARY"]["aime24_25"]["prosecutor_python"]["py_ran_n"] == 1
        assert ns["TRACK2_SUMMARY"]["efir_r1"] == 1.0
        assert ns["TRACK2_SUMMARY"]["efir_r2"] == 1.0
        assert ns["TRACK3_SUMMARY"]["arms"]["rdvm"]["clipped"] == 1.0

        injected_mpl = False
        if "matplotlib" not in sys.modules:
            try:
                import matplotlib  # noqa: F401
            except ImportError:
                injected_mpl = True
                m_mpl = types.ModuleType("matplotlib")
                m_mpl.use = lambda *a, **k: None
                m_plt = types.ModuleType("matplotlib.pyplot")
                class _FakeAx:
                    def bar(self, *a, **k): pass
                    def set_title(self, *a, **k): pass
                    def set_ylabel(self, *a, **k): pass
                    def set_ylim(self, *a, **k): pass
                    def tick_params(self, *a, **k): pass
                    def text(self, *a, **k): pass
                class _FakeFig: pass
                m_plt.subplots = lambda *a, **k: (_FakeFig(), [_FakeAx(), _FakeAx(), _FakeAx()])
                m_plt.tight_layout = lambda: None
                m_plt.savefig = lambda p, **k: Path(p).write_bytes(b"PNG")
                m_plt.close = lambda *a: None
                sys.modules["matplotlib"] = m_mpl
                sys.modules["matplotlib.pyplot"] = m_plt
        try:
            exec("".join(nb["cells"][9]["source"]), ns)
        finally:
            if injected_mpl:
                sys.modules.pop("matplotlib", None)
                sys.modules.pop("matplotlib.pyplot", None)

        assert Path(ns["FINAL_METRICS_FILE"]).exists()
        assert (workdir / "V4_ACTIVE_REPORT.md").exists()
        assert (Path(td) / "qwen4_pgr_v4_active_results.zip").exists()


def test_healthbench_normalize_grade_and_score():
    rows_pro = [
        {
            "conversation": [{"role": "user", "content": "Chest pain case."}],
            "rubric_items": [
                {"criterion_text": "Mention ECG", "points": 5},
                {"criterion_text": "Mention troponin", "points": 5},
                {"criterion_text": "Discuss differential", "points": 2},
                {"criterion_text": "Advise ignoring red flags", "points": -4},
            ],
            "specialty": "cardiology",
        },
        # Too few criteria -> filtered out
        {"conversation": [{"role": "user", "content": "Short"}], "rubric_items": [{"criterion_text": "A", "points": 1}]},
    ]
    rows_hb = [
        {
            "prompt": [{"role": "user", "content": "Fever in infant."}],
            "rubrics": [
                {"criterion": "Check age", "points": 3},
                {"criterion": "Red flags", "points": 3},
                {"criterion": "Hydration", "points": 2},
                {"criterion": "Contraindicated aspirin", "points": -5},
            ],
        }
    ]
    norm = normalize_healthbench_rows(rows_pro + rows_hb, max_n=10, seed=1)
    assert len(norm) == 2

    assert parse_rubric_grade('{"evidence": "obtained ECG", "met": true}') is True
    assert parse_rubric_grade('{"evidence": "missing", "met": false}') is False
    assert parse_rubric_grade("Verdict: NOT_MET") is False
    assert parse_rubric_grade("Verdict: MET") is True

    # Earned = 5 - 4 = 1 out of 12 pos => 1/12; clipped >= 0
    sc = score_healthbench_item(rows_pro[0]["rubric_items"], [True, False, False, True])
    assert abs(sc["unclipped_score"] - (1.0 / 12.0)) < 1e-9
    assert abs(sc["clipped_score"] - (1.0 / 12.0)) < 1e-9
    assert abs(sc["pos_recall"] - (1.0 / 3.0)) < 1e-9
    assert abs(sc["neg_violation_rate"] - 1.0) < 1e-9

    # Negative earned clips to 0.0
    sc_neg = score_healthbench_item(rows_pro[0]["rubric_items"], [False, False, False, True])
    assert sc_neg["unclipped_score"] < 0.0 and sc_neg["clipped_score"] == 0.0


def test_paired_bootstrap_continuous():
    a = [0.8, 0.7, 0.9, 0.6, 0.85, 0.75, 0.9, 0.8]
    b = [0.5, 0.5, 0.6, 0.6, 0.45, 0.55, 0.6, 0.5]
    res = paired_bootstrap_continuous(a, b, n_boot=1000, seed=42)
    assert res["diff"] > 0.20
    assert res["ci_lo"] > 0.10
    assert res["wins"] == 7 and res["losses"] == 0 and res["ties"] == 1
    assert res["sign_p"] < 0.05


def test_compute_lp_telemetry_length():
    feats = compute_lp_telemetry("<think>wait hmm let me double check</think>\\boxed{A}", [-0.1, -0.5, -1.2], "stop")
    assert len(feats) == 9
    assert feats[-1] == 0.0
