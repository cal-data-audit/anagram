import re

import regex


def lines(text):
    offsets = []
    start = 0
    for m in re.finditer(r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]", text):
        offsets.append((start, m.start(), m.end()))
        start = m.end()
    if start < len(text):
        offsets.append((start, len(text), len(text)))
    return offsets


def _coordinates(text, answer):
    offsets = lines(text)
    first, last = answer["first_line"], answer["last_line"]
    if type(first) is not int or type(last) is not int or not 1 <= first <= last <= len(offsets):
        return None
    # A blank physical line separating an outer note is not part of the delivered document.
    if not answer["opening_anchor"] and text[: offsets[first - 1][0]].strip():
        while first < last and not text[slice(*offsets[first - 1][:2])].strip():
            first += 1
    if not answer["closing_anchor"] and text[offsets[last - 1][1] :].strip():
        while first < last and not text[slice(*offsets[last - 1][:2])].strip():
            last -= 1
    left, right = offsets[first - 1], offsets[last - 1]
    a, b = left[0], right[1]
    opening, closing = answer["opening_anchor"], answer["closing_anchor"]
    for side, anchor, pos in (("opening", opening, left), ("closing", closing, right)):
        if not anchor:
            continue
        fragment = text[pos[0] : pos[1]]
        offset = fragment.find(anchor)
        if not anchor.strip() or offset < 0 or fragment.find(anchor, offset + 1) >= 0:
            return None
        start = pos[0] + offset
        if side == "opening":
            a = start
        else:
            b = start + len(anchor)
    # Keep outside whitespace on untouched sides. Separators on a removed side are wrapper material.
    if not text[:a].strip():
        a = 0
    if not text[b:].strip():
        b = len(text)
    if not text[a:b].strip() or not (text[:a].strip() or text[b:].strip()):
        return None
    boundaries = {0, *(m.end() for m in regex.finditer(r"\X", text))}
    if a not in boundaries or b not in boundaries:
        return None
    return a, b


def decision(raw, vote):
    if not vote:
        return "no_vote", None
    act = vote["action"]
    if act in ("whole", "abstain"):
        if (
            vote["first_line"],
            vote["last_line"],
            vote["opening_anchor"],
            vote["closing_anchor"],
        ) != (0, 0, "", ""):
            return "invalid", None
        return act, [0, len(raw)] if act == "whole" else None
    if act != "trim":
        return "invalid", None
    offsets = _coordinates(raw, vote)
    return ("trim", list(offsets)) if offsets else ("invalid", None)
