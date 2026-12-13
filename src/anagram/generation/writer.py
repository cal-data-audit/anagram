"""Clean and assemble staged writing before clause attribution."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..sources.render import document_text, word_count
from .editor import decision, lines
from .mirror import substantial_copy, word_ngrams
from .settings import (
    EDITOR_EFFORT,
    EDITOR_TOKEN_LIMITS,
    MIN_DOCUMENT_WORDS,
    REVIEW_MODELS,
    WRITER_TOKEN_LIMITS,
)

JUDGE = json.loads(Path(__file__).with_name("judge.json").read_text(encoding="utf-8"))


def writing(reply, model):
    if not reply.get("choices") and isinstance(reply.get("error"), dict):
        return None, reply["error"].get("message") or "provider_error"
    actual = reply.get("model", "")
    if actual != model and not re.fullmatch(re.escape(model) + r"-\d{4}-?\d{2}-?\d{2}", actual):
        return None, "unverified_model"
    choice = (reply.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    if msg.get("refusal"):
        return None, "refused"
    if choice.get("error"):
        return None, "provider_error"
    if choice.get("finish_reason") != "stop":
        return None, str(choice.get("finish_reason") or "refused")
    text = msg.get("content")
    return (text, "accepted") if isinstance(text, str) and text.strip() else (None, "empty")


def edit(router, ident, request, raw, assembled, *, models=None):
    data = {
        "writing_request": request,
        "reply_lines": [
            {"line_number": i, "text": raw[a:z]} for i, (a, z, _) in enumerate(lines(raw), 1)
        ],
    }
    if assembled is not None:
        data["assembled_reading_copy"] = assembled
    status = "no_editor"
    for model in REVIEW_MODELS if models is None else models:
        for attempt, cap in enumerate(EDITOR_TOKEN_LIMITS):
            body = {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": JUDGE["prompt"]
                        + (JUDGE["assembly"] if assembled is not None else ""),
                    },
                    {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
                ],
                "max_tokens": cap,
                "reasoning": {"effort": EDITOR_EFFORT, "exclude": True},
                "provider": {"require_parameters": True},
                "response_format": JUDGE["schema"],
            }
            reply = router.post([ident, "editor", attempt], body)
            vote, status = writing(reply, model)
            if not vote:
                continue
            try:
                action, span = decision(raw, json.loads(vote))
            except (KeyError, ValueError, TypeError, IndexError, AttributeError):
                action, span = "invalid_vote", None
            status = "editor_" + action
            if span:
                return raw[slice(*span)].strip(), "accepted"
            if action == "abstain":
                break
    return None, status


def generate_one(router, row, model, reviewers=REVIEW_MODELS):
    parent = None
    mirror_flag = False
    steps = []
    for i, template in enumerate(row["stages"]):
        message = template.replace("[[anagram:parent]]", parent) if parent is not None else template
        final = i == len(row["stages"]) - 1
        current = None
        for draw, cap in enumerate(WRITER_TOKEN_LIMITS):
            ident = [row["request_id"], model, i, draw]
            body = {
                "model": model["id"],
                "messages": [{"role": "user", "content": message}],
                "max_tokens": router.writer_limit(model["id"], message, cap),
            }
            if model["effort"] == "enabled":
                body["reasoning"] = {"enabled": True, "exclude": True}
            elif model["effort"] != "standard":
                body["reasoning"] = {"effort": model["effort"], "exclude": True}
            reply = router.post([ident, "writer"], body)
            raw, status = writing(reply, model["id"])
            current = None
            if raw:
                joined = (
                    row["prefix"] + raw.strip() + row["suffix"]
                    if final and (row["prefix"] or row["suffix"])
                    else None
                )
                current, status = edit(router, ident, message, raw, joined, models=reviewers)
                if (
                    current
                    and final
                    and word_count(
                        document_text("rendered_prose", row["prefix"] + current + row["suffix"])
                    )
                    < MIN_DOCUMENT_WORDS
                ):
                    current, status = None, f"under_{MIN_DOCUMENT_WORDS}_words"
            if current:
                break
        steps.append({"stage": i, "status": status})
        if current is None:
            return None, steps, False
        parent = current
        if (
            row["mirror"]
            and i == len(row["stages"]) - 2
            and row["task"] in ("ai_draft_revision", "ai_humanization")
        ):
            mirror_flag = substantial_copy(
                word_ngrams(document_text("rendered_prose", row["mirror"])),
                document_text("rendered_prose", parent),
            )
    text = document_text("rendered_prose", row["prefix"] + parent + row["suffix"])
    if row["mirror"]:
        mirror_flag |= substantial_copy(
            word_ngrams(document_text("rendered_prose", row["mirror"])), text
        )
    return text, steps, mirror_flag
