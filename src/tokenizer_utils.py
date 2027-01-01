"""Reference Qwen4 tiktoken tokenizer loader and readout token-ID verification."""

from __future__ import annotations

import glob
import os
from functools import lru_cache
from pathlib import Path
from typing import List

HF_CACHE_HUB = Path.home() / ".cache" / "huggingface" / "hub"
OPTION_LETTERS = [chr(ord("A") + i) for i in range(26)]  # A..Z


def find_local_qwen4_snapshot() -> Path:
    pattern = str(HF_CACHE_HUB / "models--Qwen--Qwen4-35B-A3B" / "snapshots" / "*")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Qwen4 tokenizer snapshot not found matching {pattern}")
    return Path(matches[-1])


@lru_cache(maxsize=1)
def load_qwen4_tokenizer():
    from transformers import AutoTokenizer

    snap = find_local_qwen4_snapshot()
    tok = AutoTokenizer.from_pretrained(
        str(snap),
        trust_remote_code=True,
        local_files_only=True,
    )
    return tok


def verify_readout_tokens(tok=None) -> dict:
    """Verify exact single-token IDs for option letters and readout suffix."""
    if tok is None:
        tok = load_qwen4_tokenizer()

    letter_ids = {}
    for ch in OPTION_LETTERS[:12]:  # A..L
        ids = tok.encode(ch, add_special_tokens=False)
        if len(ids) != 1:
            raise AssertionError(f"Option letter {ch!r} is not a single token: {ids}")
        letter_ids[ch] = ids[0]

    # Sanity check leading-space variant differs
    space_a = tok.encode(" A", add_special_tokens=False)
    assert space_a != [letter_ids["A"]], f"' A' should differ from 'A': {space_a} vs {letter_ids['A']}"

    # Verify suffix tokenization ("Best answer: [")
    suffix = "Best answer: ["
    suffix_ids = tok.encode(suffix, add_special_tokens=False)

    # Check concatenation boundary: "Best answer: [" + "A"
    concat_ids = tok.encode(suffix + "A", add_special_tokens=False)
    if concat_ids != suffix_ids + [letter_ids["A"]]:
        raise AssertionError(
            f"Boundary merge detected! encode('Best answer: [A')={concat_ids} "
            f"!= {suffix_ids} + {[letter_ids['A']]}"
        )

    yes_ids = tok.encode("Yes", add_special_tokens=False)
    no_ids = tok.encode("No", add_special_tokens=False)
    yes_sp_ids = tok.encode(" Yes", add_special_tokens=False)
    no_sp_ids = tok.encode(" No", add_special_tokens=False)

    return {
        "letter_ids": letter_ids,
        "suffix_ids": suffix_ids,
        "yes_ids": yes_ids,
        "no_ids": no_ids,
        "yes_sp_ids": yes_sp_ids,
        "no_sp_ids": no_sp_ids,
        "vocab_size": len(tok),
    }


def encode_no_special(tok, text: str) -> List[int]:
    return tok.encode(text, add_special_tokens=False)


def build_chat_prefix_ids(tok, user_prompt: str, assistant_prefix: str = "") -> List[int]:
    """Build exact non-thinking Qwen4 chat template prompt IDs + optional assistant prefix."""
    messages = [{"role": "user", "content": user_prompt}]
    try:
        rendered = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    # Append assistant prefix directly without adding closing turn tokens
    full = rendered + assistant_prefix
    return tok.encode(full, add_special_tokens=False)


if __name__ == "__main__":
    info = verify_readout_tokens()
    print("Verified Qwen4 tokenizer:", info)
