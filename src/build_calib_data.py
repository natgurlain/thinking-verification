"""Build supervised 4-checkpoint Answer+Path calibration JSONL from disjoint calib_paths.jsonl."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grader import answers_equivalent, cand_matches_gold, cluster_open_candidates
from prompts import OPTION_LETTERS, build_answer_query, build_path_query
from tokenizer_utils import encode_no_special, load_qwen4_tokenizer, verify_readout_tokens


def _build_answer_example(
    tok,
    letter_ids: dict,
    prefix_ids: List[int],
    candidates: List[str],
    gold: str,
    task_type: str,
    rng: random.Random,
    max_seq_len: int,
    drop_correct_prob: float = 0.10,
    meta: dict = None,
) -> dict | None:
    if not candidates:
        return None
    is_mc = task_type == "mc"
    orig_len = len(candidates)
    # Track (orig_idx, text, letter) so MC options keep their original letter even under subsetting/rotation
    entries = [
        (i, c, OPTION_LETTERS[i] if is_mc else None)
        for i, c in enumerate(candidates)
    ]
    nota_letter = OPTION_LETTERS[orig_len] if is_mc else None
    gold_orig_indices = {i for i, c, _ in entries if cand_matches_gold(i, c, gold, task_type)}

    if gold_orig_indices and rng.random() < drop_correct_prob:
        # Remove gold so reader learns to detect missing answers via NOTA (paper Sec 3.1)
        entries = [e for e in entries if e[0] not in gold_orig_indices]
        gold_orig_indices = set()
    elif not gold_orig_indices and not is_mc and rng.random() < 0.35 and len(entries) < 8:
        # Occasionally include gold for open-ended questions so positives aren't too rare
        new_i = len(entries)
        entries.append((new_i, gold, None))
        gold_orig_indices = {new_i}

    # On 25% of MC examples with >3 options, randomly drop a subset of distractors (paper Appendix D)
    if is_mc and len(entries) > 3 and rng.random() < 0.25:
        keep_n = rng.randint(2, len(entries) - 1)
        must_keep = [e for e in entries if e[0] in gold_orig_indices]
        distractors = [e for e in entries if e[0] not in gold_orig_indices]
        rng.shuffle(distractors)
        n_dist = max(0, keep_n - len(must_keep))
        kept = must_keep + distractors[:n_dist]
        kept.sort(key=lambda e: e[0])
        if kept:
            entries = kept

    if not entries:
        return None

    cands_text = [e[1] for e in entries]
    cands_orig = [e[0] for e in entries]
    mc_letters = [e[2] for e in entries] if is_mc else None

    # Randomize candidate order to kill position bias
    shift = rng.randrange(len(cands_text))
    q_text, disp_letters, disp_pos_to_entry = build_answer_query(
        cands_text,
        include_nota=True,
        cyclic_shift=shift,
        option_labels=mc_letters,
        preserve_option_letters=is_mc,
        nota_letter=nota_letter,
    )
    q_ids = encode_no_special(tok, q_text)
    full_ids = prefix_ids + q_ids
    if len(full_ids) > max_seq_len:
        return None

    cand_token_ids = [letter_ids[l] for l in disp_letters]
    target_idx = len(disp_letters) - 1  # NOTA last by default
    if gold_orig_indices:
        for disp_pos, ei in enumerate(disp_pos_to_entry):
            if ei != -1 and cands_orig[ei] in gold_orig_indices:
                target_idx = disp_pos
                break

    ex = {
        "kind": "ans",
        "input_ids": full_ids,
        "cand_token_ids": cand_token_ids,
        "target_idx": int(target_idx),
    }
    if meta:
        ex.update(meta)
    return ex


def _build_path_example(
    tok,
    letter_ids: dict,
    prefix_ids: List[int],
    path_q_ids: List[int],
    is_correct: bool,
    max_seq_len: int,
    meta: dict = None,
) -> dict | None:
    full_ids = prefix_ids + path_q_ids
    if len(full_ids) > max_seq_len:
        return None
    ex = {
        "kind": "path",
        "input_ids": full_ids,
        "cand_token_ids": [letter_ids["A"], letter_ids["B"]],
        "target_idx": 0 if is_correct else 1,
    }
    if meta:
        ex.update(meta)
    return ex


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calib-paths", required=True)
    p.add_argument("--out-train", required=True)
    p.add_argument("--out-val", required=True)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    tok = load_qwen4_tokenizer()
    tok_info = verify_readout_tokens(tok)
    letter_ids = tok_info["letter_ids"]
    path_q_ids = encode_no_special(tok, build_path_query())

    items = []
    with open(args.calib_paths) as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    # Question-level split so zero question leakage between train and val!
    ids = [it["id"] for it in items]
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * args.val_frac)))
    val_ids = set(ids[:n_val])

    train_ex, val_ex = [], []
    n_filtered = 0
    n_total_attempted = 0
    for it in items:
        is_val = it["id"] in val_ids
        bucket = val_ex if is_val else train_ex
        prompt_ids = it["prompt_ids"]
        gold = it["gold"]
        task_type = it["task_type"]

        # t=0 candidate pool: MC uses options; open uses ONLY init_candidates / quick_raw (no leakage!)
        if task_type == "mc":
            init_cands = list(it["options"])
        elif it.get("init_candidates"):
            init_cands = list(it["init_candidates"])
        else:
            init_cands, _ = cluster_open_candidates(list(it.get("quick_raw", [])), task_type, max_candidates=8)

        paths = it["sampled_paths"]
        if not paths:
            continue
        p0_ex = _build_answer_example(
            tok,
            letter_ids,
            prompt_ids,
            init_cands,
            gold,
            task_type,
            rng,
            args.max_seq_len,
            meta={"qid": it["id"], "pos": "t0", "benchmark": it["benchmark"]},
        )
        n_total_attempted += 1
        if p0_ex is not None:
            bucket.append(p0_ex)
        else:
            n_filtered += 1

        quick_raw = list(it.get("quick_raw", []))
        for pi, p_info in enumerate(paths):
            gen_ids = p_info["token_ids"]
            plen = len(gen_ids)
            is_corr = answers_equivalent(p_info.get("answer"), gold, task_type)

            # Causal open-ended candidate pool for path pi (quick_raw + random subset of prior paths)
            if task_type == "mc":
                mid_cands = init_cands
                end_cands = init_cands
            else:
                prior = [paths[j].get("answer") for j in range(pi) if paths[j].get("answer")]
                if prior and rng.random() < 0.7:
                    k_sub = rng.randint(1, len(prior))
                    prior_sub = rng.sample(prior, k_sub)
                else:
                    prior_sub = prior
                mid_cands, _ = cluster_open_candidates(quick_raw + prior_sub, task_type, max_candidates=8)
                if not mid_cands:
                    mid_cands = init_cands
                cur_ans = [p_info.get("answer")] if p_info.get("answer") else []
                end_cands, _ = cluster_open_candidates(quick_raw + prior_sub + cur_ans, task_type, max_candidates=8)
                if not end_cands:
                    end_cands = mid_cands

            # 4 positions per path: t=0 (Path Prob on EVERY path for unbiased pass@1), 2 random mid, T
            positions = [("t0", 0), ("T", plen)]
            if plen >= 120:
                m1 = rng.randint(int(plen * 0.15), int(plen * 0.50))
                m2 = rng.randint(int(plen * 0.51), int(plen * 0.88))
                positions.extend([("mid1", m1), ("mid2", m2)])
            elif plen >= 40:
                positions.append(("mid1", plen // 2))

            for label, pos in positions:
                prefix = prompt_ids + gen_ids[:pos]
                meta = {"qid": it["id"], "pi": pi, "pos": label, "benchmark": it["benchmark"]}
                # Answer Prob example (skip t0 duplicate since added above with init_cands)
                if label != "t0":
                    step_cands = end_cands if label == "T" else mid_cands
                    ae = _build_answer_example(
                        tok, letter_ids, prefix, step_cands, gold, task_type, rng, args.max_seq_len, meta=meta
                    )
                    n_total_attempted += 1
                    if ae is not None:
                        bucket.append(ae)
                    else:
                        n_filtered += 1
                # Path Prob example
                pe = _build_path_example(
                    tok, letter_ids, prefix, path_q_ids, is_corr, args.max_seq_len, meta=meta
                )
                n_total_attempted += 1
                if pe is not None:
                    bucket.append(pe)
                else:
                    n_filtered += 1

    rng.shuffle(train_ex)
    rng.shuffle(val_ex)
    Path(args.out_train).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_train, "w") as f:
        for ex in train_ex:
            f.write(json.dumps(ex) + "\n")
    with open(args.out_val, "w") as f:
        for ex in val_ex:
            f.write(json.dumps(ex) + "\n")

    stats = {
        "n_questions": len(items),
        "n_val_questions": len(val_ids),
        "train_examples": len(train_ex),
        "val_examples": len(val_ex),
        "train_ans": sum(1 for e in train_ex if e["kind"] == "ans"),
        "train_path": sum(1 for e in train_ex if e["kind"] == "path"),
        "filtered_over_max_len": n_filtered,
        "filtered_frac": round(n_filtered / max(1, n_total_attempted), 4),
    }
    print("Built calib dataset:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
