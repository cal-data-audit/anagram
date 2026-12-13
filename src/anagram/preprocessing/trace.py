"""Character provenance. All offsets are Python Unicode code points, [start, end)."""

import re
import unicodedata
from dataclasses import dataclass

import regex

WHITESPACE_RULES = (
    (re.compile(r"[^\S\n]+"), " "),
    (re.compile(r"^ +| +$", re.M), ""),
    (re.compile(r"\n{3,}"), "\n\n"),
)

PROSE_TYPOGRAPHY = str.maketrans(
    {
        "‐": "-",
        "‑": "-",
        "–": "-",
        "—": "--",
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
    }
)


@dataclass
class TracedText:
    text: str
    origins: list[tuple[int, int] | None]

    @classmethod
    def original(cls, text):
        return cls(text, [(i, i + 1) for i in range(len(text))])

    @classmethod
    def inserted(cls, text):
        return cls(text, [None] * len(text))

    def __getitem__(self, span):
        return TracedText(self.text[span], self.origins[span])

    def __add__(self, other):
        return TracedText(self.text + other.text, self.origins + other.origins)

    def bounds(self):
        points = [p for p in self.origins if p is not None]
        return (min(p[0] for p in points), max(p[1] for p in points)) if points else None

    def replacement(self, text):
        return TracedText(text, [self.bounds()] * len(text))

    def strip(self):
        a = len(self.text) - len(self.text.lstrip())
        b = len(self.text.rstrip())
        return self if a == 0 and b == len(self.text) else self[a : max(a, b)]

    def substitute(self, pattern, replacement, flags=0):
        parts, pos = [], 0
        for match in re.finditer(pattern, self.text, flags):
            if match.group() == replacement:
                continue
            parts.extend(
                [
                    self[pos : match.start()],
                    self[match.start() : match.end()].replacement(replacement),
                ]
            )
            pos = match.end()
        if not parts:
            return self
        parts.append(self[pos:])
        return join(parts)

    def source_map(self):
        """Compress consecutive copied characters; transformations retain full source ranges."""
        result = []
        for i, origin in enumerate(self.origins):
            kind = (
                "inserted"
                if origin is None
                else "linear"
                if origin[1] - origin[0] == 1
                else "replacement"
            )
            if result:
                prev = result[-1]
                if kind == prev["kind"] == "linear" and prev["source_end"] == origin[0]:
                    prev["end"] = i + 1
                    prev["source_end"] = origin[1]
                    continue
                if (
                    kind != "linear"
                    and kind == prev["kind"]
                    and origin
                    == (None if kind == "inserted" else (prev["source_start"], prev["source_end"]))
                ):
                    prev["end"] = i + 1
                    continue
            result.append(
                dict(
                    start=i,
                    end=i + 1,
                    source_start=None if origin is None else origin[0],
                    source_end=None if origin is None else origin[1],
                    kind=kind,
                )
            )
        return result


def join(parts, separator=None):
    text, origins = [], []
    for i, part in enumerate(parts):
        if i and separator is not None:
            text.append(separator.text)
            origins.extend(separator.origins)
        text.append(part.text)
        origins.extend(part.origins)
    return TracedText("".join(text), origins)


def canonicalize(value):
    """Only line endings and NFC here: indentation is needed by the structural parser."""
    value = value.substitute(r"\r\n?|\u2028|\u2029", "\n")
    value = value.substitute("\x00", "\ufffd")
    if not unicodedata.is_normalized("NFC", value.text):
        value = join(
            [
                value[m.start() : m.end()].replacement(unicodedata.normalize("NFC", m.group()))
                if unicodedata.normalize("NFC", m.group()) != m.group()
                else value[m.start() : m.end()]
                for m in regex.finditer(r"\X", value.text)
            ]
        )
    return value


def whitespace(value):
    for pattern, replacement in WHITESPACE_RULES:
        value = value.substitute(pattern, replacement)
    return value.strip()


def prose_typography(value):
    """Normalize equivalent print glyphs in rendered prose and keep their exact ancestry."""
    text = value.text.translate(PROSE_TYPOGRAPHY)
    if text == value.text:
        return value
    if "—" not in value.text:
        return TracedText(text, value.origins)
    # Both ASCII hyphens inherit the em dash's source interval and authorship annotation.
    origins = [
        origin
        for char, origin in zip(value.text, value.origins, strict=True)
        for _ in range(2 if char == "—" else 1)
    ]
    return TracedText(text, origins)


def normalize_whitespace(text):
    """The same rules on plain strings, for detecting changes without source maps."""
    for pattern, replacement in WHITESPACE_RULES:
        text = pattern.sub(replacement, text)
    return text.strip()


def project_span(source_map, start, end):
    """Project a processed span to disjoint original ranges; never bridge removed text."""
    ranges = []
    for item in source_map:
        a, b = max(start, item["start"]), min(end, item["end"])
        if a >= b or item["source_start"] is None:
            continue
        if item["kind"] == "linear":
            s, e = (
                item["source_start"] + a - item["start"],
                item["source_start"] + b - item["start"],
            )
        else:
            s, e = item["source_start"], item["source_end"]
        if ranges and s <= ranges[-1][1]:
            ranges[-1][1] = max(e, ranges[-1][1])
        else:
            ranges.append([s, e])
    return ranges
