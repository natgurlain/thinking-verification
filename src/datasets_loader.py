"""Offline loader for cached eval and disjoint 13-gram-deduped calibration train sets."""

from __future__ import annotations

import glob
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

HF_CACHE_HUB = Path.home() / ".cache" / "huggingface" / "hub"
EVALSETS_DIR = Path.home() / "llm-bench" / "evalsets"


def _find_parquet(dataset_dir: str, rel_pattern: str) -> Path:
    pattern = str(HF_CACHE_HUB / dataset_dir / "snapshots" / "*" / rel_pattern)
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Cached parquet not found: {pattern}")
    return Path(matches[-1])


def _normalize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _word_ngrams(text: str, n: int = 13) -> Set[Tuple[str, ...]]:
    words = _normalize_words(text)
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _extract_gsm8k_gold(answer_field: str) -> str:
    m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", answer_field)
    if not m:
        raise ValueError(f"No #### gold found in GSM8K answer: {answer_field[:100]}")
    return m.group(1).replace(",", "").strip()


def _extract_math_gold(solution: str) -> str:
    from grader import extract_boxed

    ans = extract_boxed(solution)
    if ans is None:
        raise ValueError(f"No \\boxed{{}} gold found in MATH solution: {solution[:120]}")
    return ans.strip()


def load_eval_sets(
    *,
    n_mmlu_pro: int = 150,
    n_math500: int = 100,
    n_gsm8k: int = 100,
    seed: int = 42,
) -> Dict[str, List[dict]]:
    import pyarrow.parquet as pq

    rng = random.Random(seed)

    # 1. MMLU-Pro test (stratified by category)
    mp_path = _find_parquet("datasets--TIGER-Lab--MMLU-Pro", "data/test-*.parquet")
    mp_table = pq.read_table(mp_path).to_pylist()
    by_cat: Dict[str, List[dict]] = defaultdict(list)
    for row in mp_table:
        opts = [str(o) for o in row["options"]]
        if len(opts) < 2 or len(opts) > 10:
            continue
        by_cat[row["category"]].append(
            {
                "id": f"mmlu_pro_{row['question_id']}",
                "benchmark": "mmlu_pro",
                "task_type": "mc",
                "category": row["category"],
                "question": row["question"],
                "options": opts,
                "gold": str(row["answer"]).strip().upper(),
            }
        )
    mmlu_pro_eval: List[dict] = []
    cats = sorted(by_cat.keys())
    for c in cats:
        rng.shuffle(by_cat[c])
    idx = 0
    while len(mmlu_pro_eval) < n_mmlu_pro:
        added = False
        for c in cats:
            if len(mmlu_pro_eval) >= n_mmlu_pro:
                break
            if idx < len(by_cat[c]):
                mmlu_pro_eval.append(by_cat[c][idx])
                added = True
        if not added:
            break
        idx += 1

    # 2. MATH-500 (stratified by level 1..5)
    m500_rows = json.loads((EVALSETS_DIR / "math500.json").read_text())
    by_lvl: Dict[int, List[dict]] = defaultdict(list)
    for i, r in enumerate(m500_rows):
        lvl = int(r.get("level", 0))
        q = r.get("problem") or r.get("question") or r.get("q")
        a = r.get("answer") or r.get("a")
        by_lvl[lvl].append(
            {
                "id": f"math500_{r.get('unique_id', i)}",
                "benchmark": "math500",
                "task_type": "math",
                "level": lvl,
                "subject": r.get("subject", ""),
                "question": str(q),
                "options": [],
                "gold": str(a).strip(),
            }
        )
    math500_eval: List[dict] = []
    lvls = sorted(by_lvl.keys())
    per_lvl = max(1, n_math500 // max(1, len(lvls)))
    for l in lvls:
        rng.shuffle(by_lvl[l])
        math500_eval.extend(by_lvl[l][:per_lvl])
    # Fill remainder if n_math500 not divisible by len(lvls)
    if len(math500_eval) < n_math500:
        leftovers = [x for l in lvls for x in by_lvl[l][per_lvl:]]
        rng.shuffle(leftovers)
        math500_eval.extend(leftovers[: n_math500 - len(math500_eval)])
    math500_eval = math500_eval[:n_math500]

    # 3. GSM8K test-300
    gsm_rows = json.loads((EVALSETS_DIR / "gsm8k-test-300.json").read_text())
    gsm_all = []
    for i, r in enumerate(gsm_rows):
        q = r.get("question") or r.get("q")
        a = r.get("answer") or r.get("a")
        if "####" in str(a):
            a = _extract_gsm8k_gold(str(a))
        gsm_all.append(
            {
                "id": f"gsm8k_{i}",
                "benchmark": "gsm8k",
                "task_type": "gsm8k",
                "question": str(q),
                "options": [],
                "gold": str(a).replace(",", "").strip(),
            }
        )
    rng.shuffle(gsm_all)
    gsm8k_eval = gsm_all[:n_gsm8k]

    return {
        "mmlu_pro": mmlu_pro_eval,
        "math500": math500_eval,
        "gsm8k": gsm8k_eval,
    }


def load_aime_eval() -> List[dict]:
    rows = json.loads((EVALSETS_DIR / "aime2425.json").read_text())
    out = []
    for r in rows:
        out.append(
            {
                "id": f"aime_{r['id']}",
                "benchmark": "aime",
                "task_type": "math",
                "question": str(r["q"]),
                "options": [],
                "gold": str(r["a"]).strip(),
            }
        )
    return out


def _build_eval_dedup_index(eval_sets: Dict[str, List[dict]], extra_items: List[dict] = ()) -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    exact: Set[str] = set()
    ngrams: Set[Tuple[str, ...]] = set()
    for items in eval_sets.values():
        for it in items:
            q = it["question"]
            exact.add(" ".join(_normalize_words(q)))
            ngrams.update(_word_ngrams(q, 13))
    for it in extra_items:
        q = it["question"]
        exact.add(" ".join(_normalize_words(q)))
        ngrams.update(_word_ngrams(q, 13))
    return exact, ngrams


def _is_contaminated(question: str, exact: Set[str], ngrams: Set[Tuple[str, ...]]) -> bool:
    norm = " ".join(_normalize_words(question))
    if norm in exact:
        return True
    for ng in _word_ngrams(question, 13):
        if ng in ngrams:
            return True
    return False


def load_calib_train_sets(
    eval_sets: Dict[str, List[dict]],
    *,
    n_math: int = 150,
    n_gsm8k: int = 100,
    n_mmlu: int = 150,
    seed: int = 123,
) -> Tuple[List[dict], dict]:
    """Load disjoint calibration training questions with strict exact + 13-gram dedup."""
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    # Dedup against selected eval sets + FULL math500 + gsm8k-test-300 + aime2425
    extra = []
    for r in json.loads((EVALSETS_DIR / "math500.json").read_text()):
        extra.append({"question": str(r.get("problem") or r.get("question") or r.get("q"))})
    for r in json.loads((EVALSETS_DIR / "gsm8k-test-300.json").read_text()):
        extra.append({"question": str(r.get("question") or r.get("q"))})
    extra.extend(load_aime_eval())

    exact_idx, ng_idx = _build_eval_dedup_index(eval_sets, extra_items=extra)
    stats = {"dropped_math": 0, "dropped_gsm8k": 0, "dropped_mmlu": 0}
    out: List[dict] = []

    # 1. MATH-lighteval train
    math_path = _find_parquet("datasets--DigitalLearningGmbH--MATH-lighteval", "data/train-*.parquet")
    math_rows = pq.read_table(math_path).to_pylist()
    rng.shuffle(math_rows)
    kept_math = 0
    for i, r in enumerate(math_rows):
        if kept_math >= n_math:
            break
        q = str(r["problem"])
        if _is_contaminated(q, exact_idx, ng_idx):
            stats["dropped_math"] += 1
            continue
        try:
            gold = _extract_math_gold(str(r["solution"]))
        except ValueError:
            continue
        if len(q) > 1200:
            continue
        out.append(
            {
                "id": f"train_math_{i}",
                "benchmark": "math_train",
                "task_type": "math",
                "question": q,
                "options": [],
                "gold": gold,
            }
        )
        kept_math += 1

    # 2. GSM8K train
    gsm_path = _find_parquet("datasets--openai--gsm8k", "main/train-*.parquet")
    gsm_rows = pq.read_table(gsm_path).to_pylist()
    rng.shuffle(gsm_rows)
    kept_gsm = 0
    for i, r in enumerate(gsm_rows):
        if kept_gsm >= n_gsm8k:
            break
        q = str(r["question"])
        if _is_contaminated(q, exact_idx, ng_idx):
            stats["dropped_gsm8k"] += 1
            continue
        try:
            gold = _extract_gsm8k_gold(str(r["answer"]))
        except ValueError:
            continue
        out.append(
            {
                "id": f"train_gsm8k_{i}",
                "benchmark": "gsm8k_train",
                "task_type": "gsm8k",
                "question": q,
                "options": [],
                "gold": gold,
            }
        )
        kept_gsm += 1

    # 3. cais/mmlu auxiliary_train (fallback to validation/dev if schema differs)
    mmlu_path = _find_parquet("datasets--cais--mmlu", "all/auxiliary_train-*.parquet")
    mmlu_rows = pq.read_table(mmlu_path).to_pylist()
    rng.shuffle(mmlu_rows)
    kept_mmlu = 0
    for i, r in enumerate(mmlu_rows):
        if kept_mmlu >= n_mmlu:
            break
        # Handle nested {"train": {...}} schema used by cais/mmlu auxiliary_train
        rec = r.get("train") if isinstance(r.get("train"), dict) else r
        q = str(rec.get("question", "")).strip()
        choices = [str(c) for c in rec.get("choices", [])]
        ans = rec.get("answer")
        if not q or len(choices) < 2 or len(choices) > 10 or ans is None:
            continue
        if len(q) > 1200:
            continue
        if _is_contaminated(q, exact_idx, ng_idx):
            stats["dropped_mmlu"] += 1
            continue
        gold_idx = int(ans)
        if not (0 <= gold_idx < len(choices)):
            continue
        out.append(
            {
                "id": f"train_mmlu_{i}",
                "benchmark": "mmlu_train",
                "task_type": "mc",
                "question": q,
                "options": choices,
                "gold": chr(ord("A") + gold_idx),
            }
        )
        kept_mmlu += 1

    stats.update({"kept_math": kept_math, "kept_gsm8k": kept_gsm, "kept_mmlu": kept_mmlu, "total": len(out)})
    return out, stats


def assert_zero_overlap(train_items: List[dict], eval_sets: Dict[str, List[dict]]) -> None:
    exact_idx, ng_idx = _build_eval_dedup_index(eval_sets)
    overlaps = [it["id"] for it in train_items if _is_contaminated(it["question"], exact_idx, ng_idx)]
    if overlaps:
        raise AssertionError(f"Train/eval overlap detected on {len(overlaps)} items: {overlaps[:10]}")
