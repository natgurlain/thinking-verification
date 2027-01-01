"""Exact PGR prompts (arXiv:2612.29759 Appendix D) and task CoT templates."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

OPTION_LETTERS = [chr(ord("A") + i) for i in range(26)]
NOTA_TEXT = "None of the above"

QUICK_ANSWER_PREFILL = "The final answer is \\boxed{"
FORCED_STOP_SUFFIX = "\nI have to stop here. The final answer is \\boxed{"


def build_mc_user_prompt(question: str, options: Sequence[str]) -> str:
    lines = [f"Question: {question.strip()}", "", "Options:"]
    for i, opt in enumerate(options):
        lines.append(f"[{OPTION_LETTERS[i]}] {opt.strip()}")
    lines.append("")
    lines.append(
        "Please reason step by step, and put your final option letter "
        "within \\boxed{} (for example, \\boxed{A})."
    )
    return "\n".join(lines)


def build_open_user_prompt(question: str) -> str:
    return (
        f"Question: {question.strip()}\n\n"
        "Please reason step by step, and put your final answer within \\boxed{}."
    )


def cyclic_permute(items: Sequence[str], shift: int) -> Tuple[List[str], List[int]]:
    """Cyclically rotate items by shift; returns (rotated_items, orig_indices)."""
    n = len(items)
    if n == 0:
        return [], []
    s = shift % n
    orig_indices = [(i + s) % n for i in range(n)]
    rotated = [items[idx] for idx in orig_indices]
    return rotated, orig_indices


def build_answer_query(
    candidates: Sequence[str],
    *,
    include_nota: bool = True,
    cyclic_shift: int = 0,
    option_labels: Optional[Sequence[str]] = None,
    preserve_option_letters: bool = False,
    nota_letter: Optional[str] = None,
) -> Tuple[str, List[str], List[int]]:
    """Build PGR Answer Probability readout query (Appendix D).

    Args:
        candidates: Candidate answer strings (excluding NOTA).
        include_nota: Whether to append "None of the above" as the final option.
        cyclic_shift: Cyclic rotation applied ONLY to non-NOTA candidates to remove
            position bias while keeping NOTA last (matches paper Sec D).
        option_labels: Optional custom labels for non-NOTA candidates (when
            `preserve_option_letters=True`) or for all displayed options (when
            `preserve_option_letters=False`).
        preserve_option_letters: If True, keep each candidate bound to its original
            letter when cyclically rotated (MC mode per paper Appendix D).
        nota_letter: Optional explicit letter for NOTA when `preserve_option_letters=True`.

    Returns:
        query_text: Temporary readout prompt appended after reasoning prefix r_{<=t}.
        displayed_letters: Option letters in displayed order (e.g. ['A', 'B', ..., 'L']).
        orig_indices: Mapping from displayed position -> index into original `candidates`,
            with `-1` denoting NOTA.
    """
    if cyclic_shift and len(candidates) > 1:
        rot_cands, orig_idx = cyclic_permute(candidates, cyclic_shift)
    else:
        rot_cands = list(candidates)
        orig_idx = list(range(len(candidates)))

    if preserve_option_letters:
        base_letters = (
            list(option_labels)
            if option_labels is not None
            else list(OPTION_LETTERS[: len(candidates)])
        )
        if len(base_letters) != len(candidates):
            raise ValueError("option_labels length must match candidates when preserve_option_letters=True")
        letters = [base_letters[i] for i in orig_idx]
        if include_nota:
            rot_cands.append(NOTA_TEXT)
            orig_idx.append(-1)
            if nota_letter is not None:
                n_ltr = nota_letter
            else:
                max_idx = max((OPTION_LETTERS.index(l) for l in base_letters), default=-1)
                if max_idx + 1 >= len(OPTION_LETTERS):
                    raise ValueError("No letter left for NOTA option")
                n_ltr = OPTION_LETTERS[max_idx + 1]
            letters.append(n_ltr)
        n = len(rot_cands)
        if n > 26:
            raise ValueError(f"Too many candidates for single-letter options: {n}")
    else:
        if include_nota:
            rot_cands.append(NOTA_TEXT)
            orig_idx.append(-1)

        n = len(rot_cands)
        if n > 26:
            raise ValueError(f"Too many candidates for single-letter options: {n}")

        if option_labels is not None:
            if len(option_labels) != n:
                raise ValueError("option_labels length must match displayed candidates")
            letters = list(option_labels)
        else:
            letters = OPTION_LETTERS[:n]

    lines = ["\n\nDecision. Candidate final answers:"]
    for ltr, text in zip(letters, rot_cands):
        lines.append(f"[{ltr}] {text}")
    lines.append("")
    if n == 1:
        letter_list = f"[{letters[0]}]"
    elif n == 2:
        letter_list = f"[{letters[0]}], [{letters[1]}]"
    else:
        letter_list = ", ".join(f"[{l}]" for l in letters[:-1]) + f" or [{letters[-1]}]"
    lines.append(f"Which candidate is the correct final answer? Choose exactly one of {letter_list}.")
    lines.append("Best answer: [")
    return "\n".join(lines), letters, orig_idx


def build_path_query() -> str:
    """Build PGR Path Probability readout query (Appendix D; no candidates listed)."""
    return (
        "\n\nDecision. If I keep reasoning from here, will my final answer be correct?\n"
        "[A] Yes\n"
        "[B] No\n\n"
        "Choose exactly one of [A], [B].\n"
        "Best answer: ["
    )


def build_cwsc_query() -> str:
    """Build CW-SC self-verification readout query (matching paper Sec C.1)."""
    return (
        "\n\nDecision. Is the final answer in the reasoning above correct?\n"
        "[A] Yes\n"
        "[B] No\n\n"
        "Choose exactly one of [A], [B].\n"
        "Best answer: ["
    )
