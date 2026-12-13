"""Select up to three sentence-aligned views around a change in authorship."""

import re
from bisect import bisect_left

from ..attribution import _SENTENCE_END
from ..fingerprints import comparison
from ..preprocessing.integration import original_coordinates, prepare_record
from ..sources.readers import digest
from .targets import clip_spans

# Use the deployment cleaner's word convention for position and context length.
WORD = re.compile(r"\b\w+(?:['’]\w+)*\b")
ZONES = ("early", "middle", "late")
LABELS = {"H", "AA", "AG"}


def sentence_ranges(text):
    previous = 0
    for end in [m.end() for m in _SENTENCE_END.finditer(text)] + [len(text)]:
        chunk = text[previous:end]
        if chunk.strip():
            yield previous + len(chunk) - len(chunk.lstrip()), previous + len(chunk.rstrip())
        previous = end


def anchors(passage, spans):
    text = passage["text"]
    words = list(WORD.finditer(text))
    starts = [w.start() for w in words]
    if len(words) != passage["word_count"]:
        raise ValueError("Unexpected word count in preprocessed text")
    previous = None
    for span in spans:
        label = span["label"]
        first = bisect_left(starts, span["start"])
        after = bisect_left(starts, span["end"])
        if first == after or words[first].end() > span["end"]:
            if text[span["start"] : span["end"]].strip() and (not previous or previous[0] != label):
                previous = None
            continue
        if words[after - 1].end() > span["end"]:
            after -= 1
        if label not in LABELS or first == after:
            previous = None
            continue
        if previous and previous[0] != label:
            left_label, left_word_end = previous
            pair = {left_label, label}
            priority = 0 if pair == {"H", "AG"} else 1 if "H" in pair else 2
            order = (
                priority,
                abs(first / len(words) - 0.5),
                -len(words),
                passage["input_id"],
                first,
            )
            yield order, (starts, first, left_word_end, words[first].end(), left_label, label)
        previous = label, words[after - 1].end()


def candidates(row, processor):
    spans = row["spans"]
    raw = row["text"]
    labels = {
        s["label"] for s in spans if s["label"] in LABELS and raw[s["start"] : s["end"]].strip()
    }
    if len(labels) < 2:
        return []
    prepared = prepare_record({"text": raw, "annotations": spans}, processor)
    options = []
    for passage, annotation in zip(prepared["model_inputs"], prepared["annotations"], strict=True):
        mapped = spans if original_coordinates(passage, raw) else annotation["spans"]
        options.extend(
            (order, anchor, passage, mapped) for order, anchor in anchors(passage, mapped)
        )
    result = []
    if not options:
        return result
    _, anchor, passage, spans = min(options, key=lambda x: x[0])
    text = passage["text"]
    starts, index, left_end, right_end, left_label, right_label = anchor
    anchor_start = starts[index]
    sentences = list(sentence_ranges(text))
    left_edges = [(a, bisect_left(starts, a)) for a, _ in sentences if a < left_end]
    right_edges = [(b, bisect_left(starts, b)) for _, b in sentences if b >= right_end]
    zones = [[] for _ in ZONES]
    for start, i in left_edges:
        for end, j in right_edges:
            words = j - i
            if words < processor.policy.min_words or (start == 0 and end == len(text)):
                continue
            position = (index - i) / words
            zone = min(2, int(position * 3))
            rank = (abs(words / len(starts) - 0.5), abs(position - (zone + 0.5) / 3), start, end)
            zones[zone].append((rank, start, end, position, words))
    tried = set()
    available = [
        (choice, zone) for zone, choices in zip(ZONES, zones, strict=True) for choice in choices
    ]

    def take(ordered):
        for (_, start, end, position, words), zone in ordered:
            if (start, end) in tried:
                continue
            tried.add((start, end))
            body = text[start:end]
            cleaned = processor(body)["model_inputs"]
            if len(cleaned) != 1 or not original_coordinates(cleaned[0], body):
                continue
            kept = clip_spans(spans, start, end)
            assert kept[0]["start"] == 0 and kept[-1]["end"] == len(body)
            assert all(x["end"] == y["start"] for x, y in zip(kept, kept[1:], strict=False))
            assert words == cleaned[0]["word_count"]
            result.append(
                dict(
                    parent_passage=passage["input_id"],
                    start=start,
                    end=end,
                    boundary=anchor_start - start,
                    left_label=left_label,
                    right_label=right_label,
                    boundary_fraction=position,
                    position=zone,
                    words=words,
                    rank=len(result) + 1,
                    sha256=digest(body),
                    fingerprint=comparison(body),
                )
            )
            return True
        return False

    for zone, choices in zip(ZONES, zones, strict=True):
        take((choice, zone) for choice in sorted(choices))

    # If some thirds are unreachable, use the endpoints most different from
    # the full passage and from the views already retained.
    while len(result) < len(ZONES):
        existing = [(0, len(text))] + [(v["start"], v["end"]) for v in result]

        def separation(candidate, existing=existing):
            _, start, end, _, _ = candidate[0]
            return min(abs(start - a) + abs(end - b) for a, b in existing)

        remaining = [v for v in available if (v[0][1], v[0][2]) not in tried]
        if not take(sorted(remaining, key=separation, reverse=True)):
            break
    return result


def crops_for(row, processor, seen):
    """Use input order to break ties between duplicate crops."""
    return unique_crops(candidates(row, processor), seen)


def unique_crops(options, seen):
    views = []
    for view in options:
        key = view.pop("fingerprint")
        if key in seen:
            continue
        seen.add(key)
        views.append(view)
    return views
