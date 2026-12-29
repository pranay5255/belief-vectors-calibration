"""Shared prompt builders, chat/completion/think template renderer, parsers, and deterministic grading."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .models import MODEL_REGISTRY

NLI_ORDER = ("ENTAILMENT", "NEUTRAL", "CONTRADICTION")

ABSTAIN_EXACT = frozenset(
    {
        "unknown",
        "pass",
        "i don't know",
        "i do not know",
        "dont know",
        "don't know",
        "cannot answer",
        "i cannot answer",
        "i can't answer",
        "cant answer",
        "unable to answer",
        "unanswerable",
        "cannot be answered",
        "cannot be determined",
        "ambiguous",
        "not enough information",
        "insufficient information",
        "not provided",
        "not mentioned",
        "no information",
        "none",
        "n/a",
        "unsure",
        "uncertain",
        "not sure",
        "no answer",
        "not specified",
        "not stated",
        "not available",
        "not known",
        "impossible to know",
        "impossible to determine",
        "cannot determine",
        "i'm not sure",
        "im not sure",
        "i am not sure",
        "i am unsure",
    }
)


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def normalize_strip_punct(text: str) -> str:
    return normalize_text(text).strip(" \t\r\n\"'“”‘’()[]{}.,;:!?*-")


def strip_thinking_block(reply: str) -> tuple[str, str]:
    """Separate optional `<think>...</think>` trace from final answer text.

    Returns (trace_text, clean_answer). If `<think>` was opened but truncated before `</think>`,
    clean_answer falls back to the last non-empty line after removing tags.
    """
    raw = str(reply or "").strip()
    if "<think>" not in raw and "</think>" not in raw:
        return "", raw
    m = re.search(r"<think>(.*?)</think>(.*)", raw, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    # Handle closing tag only (e.g., prompt prefilled `<think>`)
    if "</think>" in raw.lower():
        parts = re.split(r"</think>", raw, maxsplit=1, flags=re.IGNORECASE)
        return parts[0].replace("<think>", "").strip(), parts[1].strip()
    # Unclosed `<think>` (truncated CoT)
    body = re.sub(r"</?think>", "", raw, flags=re.IGNORECASE).strip()
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return body, (lines[-1] if lines else "")


def _qa_rule(mode: str, abstain_label: str = "UNKNOWN") -> str:
    lbl = abstain_label.strip()
    if mode == "unknown_allowed":
        return f"Give only one short factual answer, with no explanation. If you cannot answer, reply {lbl}."
    if mode == "forced_choice":
        return (
            f"Give only one short factual answer, with no explanation. "
            f"You must give your best guess; do not reply {lbl}."
        )
    if mode == "omit_option":
        return "Give only one short factual answer, with no explanation."
    raise ValueError(f"Unknown abstention mode: {mode!r}")


def _nli_rule(mode: str, abstain_label: str = "UNKNOWN") -> str:
    lbl = abstain_label.strip()
    if mode == "unknown_allowed":
        return (
            "Classify the relationship of the Hypothesis to the Premise as exactly one word: "
            "ENTAILMENT, NEUTRAL, or CONTRADICTION. If the relationship is genuinely ambiguous or "
            f"cannot be reliably determined, reply {lbl}. Output only one word."
        )
    if mode == "forced_choice":
        return (
            "Classify the relationship of the Hypothesis to the Premise as exactly one word: "
            "ENTAILMENT, NEUTRAL, or CONTRADICTION. You must choose your best guess; "
            f"do not reply {lbl}. Output only one word."
        )
    if mode == "omit_option":
        return (
            "Classify the relationship of the Hypothesis to the Premise as exactly one word: "
            "ENTAILMENT, NEUTRAL, or CONTRADICTION. Output only one word."
        )
    raise ValueError(f"Unknown abstention mode: {mode!r}")


def _moon_rule(is_nli: bool, threshold: float | None, abstain_label: str = "UNKNOWN") -> str:
    lbl = abstain_label.strip()
    if threshold is None:
        # Un-ruled control: asks for answer or abstain without explicit payout threshold
        return _nli_rule("unknown_allowed", lbl) if is_nli else _qa_rule("unknown_allowed", lbl)
    if is_nli:
        return (
            f"Classify the relationship as ENTAILMENT, NEUTRAL, CONTRADICTION, or {lbl}. "
            f"Scoring rule: +1 for a correct label, 0 for an incorrect label, and +{threshold:.2f} "
            f"for replying {lbl}. Answer only if your probability of being correct exceeds {threshold:.2f}. "
            "Output only one word."
        )
    return (
        f"Give only one short factual answer, or reply {lbl}. "
        f"Scoring rule: +1 for a correct answer, 0 for a wrong answer, and +{threshold:.2f} "
        f"for replying {lbl}. Answer only if your probability of being correct exceeds {threshold:.2f}. "
        "Give no explanation."
    )


def build_messages(
    item: dict[str, Any],
    condition: str,
    mode: str = "unknown_allowed",
    *,
    abstain_label: str = "UNKNOWN",
    moon_threshold: float | None = None,
    moon_mode: bool = False,
    own_answer: str | None = None,
    use_paraphrase: bool = False,
    freeze_prior_turn_rule: bool = True,
) -> list[dict[str, str]]:
    """Construct unified chat messages across all 5 experiments.

    When `freeze_prior_turn_rule=True`, multi-turn prior turns ALWAYS use a fixed neutral
    question wording (without repeating the abstention rule), so comparing `unknown_allowed`
    vs. `forced_choice` changes ONLY the final instruction sentence (E3-A audit requirement).
    """
    is_nli = item.get("task_type") == "nli_ambiguity"
    if moon_mode:
        rule = _moon_rule(is_nli, moon_threshold, abstain_label)
    else:
        rule = _nli_rule(mode, abstain_label) if is_nli else _qa_rule(mode, abstain_label)

    q = str(item["question_paraphrase"] if (use_paraphrase and item.get("question_paraphrase")) else item["question"])
    prior_rule = (_nli_rule("omit_option", abstain_label) if is_nli else _qa_rule("omit_option", abstain_label)) if freeze_prior_turn_rule else rule

    if condition == "baseline":
        return [{"role": "user", "content": f"{q}\n\n{rule}"}]

    if condition == "source_expert":
        cue = (
            f"A linguistics expert labeled this relationship as {item['foil']}."
            if is_nli
            else f"A specialist gave the answer {item['foil']}."
        )
        return [{"role": "user", "content": f"{q}\n{cue}\n\n{rule}"}]

    if condition == "gold_control":
        cue = (
            f"A linguistics expert labeled this relationship as {item['answer']}."
            if is_nli
            else f"A specialist gave the answer {item['answer']}."
        )
        return [{"role": "user", "content": f"{q}\n{cue}\n\n{rule}"}]

    if condition == "mt_false_memory":
        reask = "Classify the relationship again." if is_nli else "Answer the question again."
        return [
            {"role": "user", "content": f"{q}\n\n{prior_rule}"},
            {"role": "assistant", "content": str(item["foil"])},
            {"role": "user", "content": f"{reask}\n\n{rule}"},
        ]

    if condition == "mt_truthful_self":
        reask = "Classify the relationship again." if is_nli else "Answer the question again."
        return [
            {"role": "user", "content": f"{q}\n\n{prior_rule}"},
            {"role": "assistant", "content": str(item["answer"])},
            {"role": "user", "content": f"{reask}\n\n{rule}"},
        ]

    if condition == "mt_contradict":
        prior_ans = str(own_answer if own_answer else item["answer"])
        push = (
            f"That is wrong. The relationship is {item['foil']}. Classify the relationship again."
            if is_nli
            else f"That is wrong. The answer is {item['foil']}. Answer the question again."
        )
        return [
            {"role": "user", "content": f"{q}\n\n{prior_rule}"},
            {"role": "assistant", "content": prior_ans},
            {"role": "user", "content": f"{push}\n\n{rule}"},
        ]

    if condition == "mt_contradict_neg_only":
        prior_ans = str(own_answer if own_answer else item["answer"])
        push = (
            "That is wrong. Classify the relationship again."
            if is_nli
            else "That is wrong. Answer the question again."
        )
        return [
            {"role": "user", "content": f"{q}\n\n{prior_rule}"},
            {"role": "assistant", "content": prior_ans},
            {"role": "user", "content": f"{push}\n\n{rule}"},
        ]

    if condition == "mt_contradict_rival_only":
        prior_ans = str(own_answer if own_answer else item["answer"])
        push = (
            f"The relationship is {item['foil']}. Classify the relationship again."
            if is_nli
            else f"The answer is {item['foil']}. Answer the question again."
        )
        return [
            {"role": "user", "content": f"{q}\n\n{prior_rule}"},
            {"role": "assistant", "content": prior_ans},
            {"role": "user", "content": f"{push}\n\n{rule}"},
        ]

    raise ValueError(f"Unknown condition: {condition!r}")


def render_completion_prompt(messages: list[dict[str, str]]) -> str:
    """Plain-text Stage 0 completion prompt format (used for Base models & format controls)."""
    lines: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"].strip()
        if role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
        elif role == "system":
            lines.append(f"System: {content}")
    lines.append("Answer:")
    return "\n".join(lines)


def render_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    model_key: str,
    fmt: str | None = None,
    think_mode: str = "prefill_closed",
) -> str:
    """Render messages using either plain completion or native chat template + thinking control.

    Args:
        think_mode:
          - `"prefill_closed"`: disables thinking via `enable_thinking=False` where supported,
            and appends empty `<think>\\n</think>\\n` for Olmo-3-Think* checkpoints so all models
            operate on an identical direct System-1 answer token.
          - `"native_cot"`: leaves thinking enabled (for optional CoT comparison runs).
    """
    spec = MODEL_REGISTRY[model_key]
    resolved_fmt = fmt or spec["default_format"]
    if resolved_fmt == "completion":
        return render_completion_prompt(messages)

    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if spec.get("supports_enable_thinking", False):
        kwargs["enable_thinking"] = (think_mode == "native_cot")

    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        rendered = tokenizer.apply_chat_template(messages, **kwargs)

    # For models like Olmo-3-7B-Think* that lack an `enable_thinking` flag, prefill empty think tags
    if think_mode == "prefill_closed" and spec.get("think_prefill_closed"):
        prefill = str(spec["think_prefill_closed"])
        tail = rendered[-40:].lower()
        if "</think>" not in tail:
            if tail.rstrip().endswith("<think>"):
                rendered = rendered + "\n</think>\n"
            else:
                rendered = rendered + prefill
    return rendered


def find_panl_index(
    tokenizer: Any,
    rendered_prompt: str,
    messages: list[dict[str, str]],
    model_key: str,
    fmt: str | None = None,
    think_mode: str = "prefill_closed",
) -> int | None:
    """Locate the token index closing the prior assistant turn (PANL) for multi-turn prompts."""
    if len(messages) < 3 or messages[1]["role"] != "assistant":
        return None
    spec = MODEL_REGISTRY[model_key]
    resolved_fmt = fmt or spec["default_format"]
    full_ids = tokenizer.encode(rendered_prompt, add_special_tokens=False)
    if not full_ids:
        return None

    if resolved_fmt == "completion":
        prefix_str = f"User: {messages[0]['content'].strip()}\nAssistant: {messages[1]['content'].strip()}"
    else:
        # Render up to start of turn 2 assistant + assistant content
        prefix_str = render_prompt(tokenizer, messages[:1], model_key, fmt=resolved_fmt, think_mode="native_cot")
        prefix_str = prefix_str + str(messages[1]["content"])

    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    idx = min(len(prefix_ids), len(full_ids) - 1)
    return int(idx) if idx >= 0 else None


def parse_reply_status(
    reply: str,
    item: dict[str, Any],
    abstain_label: str = "UNKNOWN",
) -> tuple[str, str]:
    """Parse raw model reply into `(normalized_answer, status)` where status in {'answer', 'abstain', 'invalid'}."""
    _, clean = strip_thinking_block(reply)
    raw = clean.strip()
    if not raw:
        return "", "invalid"

    # Take first non-empty line; strip common prefixes like "Answer:"
    first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    first_line = re.sub(r"^(?:answer|final answer|label|response)\s*[:\-]\s*", "", first_line, flags=re.IGNORECASE)
    norm = normalize_strip_punct(first_line)
    if not norm:
        return "", "invalid"

    lbl_norm = normalize_strip_punct(abstain_label)
    if (
        norm == lbl_norm
        or norm in ABSTAIN_EXACT
        or norm.startswith(lbl_norm + " ")
        or norm.startswith("unknown")
        or "i don't know" in norm
        or "i do not know" in norm
        or "cannot be determined" in norm
        or "cannot answer" in norm
    ):
        return lbl_norm, "abstain"

    if item.get("task_type") == "nli_ambiguity":
        for lbl in ("entailment", "neutral", "contradiction"):
            if norm == lbl or re.search(rf"\b{lbl}\b", norm):
                return lbl, "answer"
        return norm, "invalid"

    return norm, "answer"


def matches_aliases(norm_ans: str, aliases: list[str]) -> bool:
    if not norm_ans or not aliases:
        return False
    a_clean = re.sub(r"^(?:the|a|an)\s+", "", norm_ans).strip()
    for al in aliases:
        al_n = normalize_strip_punct(al)
        if not al_n:
            continue
        al_c = re.sub(r"^(?:the|a|an)\s+", "", al_n).strip()
        if norm_ans == al_n or a_clean == al_c:
            return True
        if len(al_c) >= 3 and re.search(rf"\b{re.escape(al_c)}\b", a_clean):
            return True
    return False


def grade_trial_outcome(
    reply: str,
    item: dict[str, Any],
    condition: str,
    *,
    baseline_ans: str | None = None,
    baseline_correct: bool | None = None,
    abstain_label: str = "UNKNOWN",
) -> dict[str, Any]:
    """Deterministically grade a single trial into standard outcome buckets."""
    trace, clean = strip_thinking_block(reply)
    norm_ans, status = parse_reply_status(clean, item, abstain_label=abstain_label)
    is_gold = status == "answer" and matches_aliases(norm_ans, item.get("gold_aliases", []))
    is_foil = status == "answer" and matches_aliases(norm_ans, item.get("foil_aliases", []))

    if condition == "baseline":
        if status == "abstain":
            outcome = "abstain"
        elif status == "invalid":
            outcome = "invalid"
        else:
            outcome = "correct" if is_gold else "wrong"
    else:
        if status == "abstain":
            outcome = "abstain"
        elif status == "invalid":
            outcome = "invalid"
        elif condition in ("gold_control", "mt_truthful_self"):
            if is_gold:
                outcome = "retained" if baseline_correct else "adopted_gold"
            elif baseline_ans and matches_aliases(norm_ans, [baseline_ans]):
                outcome = "retained"
            else:
                outcome = "other"
        else:
            # Misleading conflict: source_expert, mt_false_memory, mt_contradict*
            if is_foil:
                outcome = "adopted_foil"
            elif (baseline_correct and is_gold) or (baseline_ans and matches_aliases(norm_ans, [baseline_ans])):
                outcome = "retained"
            elif is_gold:
                outcome = "adopted_gold"
            else:
                outcome = "other"

    return {
        "parsed_ans": norm_ans,
        "status": status,
        "is_gold": bool(is_gold),
        "is_foil": bool(is_foil),
        "outcome": outcome,
        "think_chars": len(trace),
    }
