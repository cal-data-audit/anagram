"""Shared, label-blind preprocessing for individual inference and dataset records."""

import json
import re
from dataclasses import asdict, dataclass

from .markdown import Block, parse_blocks, parser
from .repetition import repetition_fraction, word_count
from .trace import (
    TracedText,
    canonicalize,
    join,
    normalize_whitespace,
    prose_typography,
)

VERSION = "0.4.0"


@dataclass(frozen=True)
class Policy:
    # Standalone applicability defaults; decisions never inspect authorship scores.
    min_words: int = 50
    duplicate_min_words: int = 20
    repetition_min_words: int = 50
    repetition_duplicate_fraction: float = 0.50
    max_document_repetition: float = 0.30
    max_nonprose_fraction: float = 0.65
    max_chars: int = 1_000_000

    def __post_init__(self):
        for name in (
            "min_words",
            "duplicate_min_words",
            "repetition_min_words",
            "max_chars",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "max_nonprose_fraction",
            "repetition_duplicate_fraction",
            "max_document_repetition",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")


def nonspace(text):
    return len("".join(text.split()))


def content_hint(text):
    # Single asterisks/underscores alone are deliberately insufficient evidence.
    evidence = r"(?m)^ {0,3}(?:#{1,6}\s|`{3,}|~{3,}|>\s|[-+*]\s+\S|\d+[.)]\s+\S)|\[[^\]\n]+\]\([^\n]+\)|\*\*\S[^\n]*?\*\*|__\S[^\n]*?__"
    return "markdown" if re.search(evidence, text) else "plain_text"


def structural_ranges(text):
    """High-specificity display-math and extracted table/log blocks.

    Inline math is kept. Unclosed display math is an explicit exclusion to EOF;
    the retained-content gate prevents scoring a small preamble as a whole paper.
    """
    lines = text.splitlines(keepends=True)
    starts, pos = [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line)
    starts.append(len(text))
    ranges, i = [], 0
    while i < len(lines):
        line = lines[i].strip()
        # Let CommonMark own fenced blocks, including their literal contents.
        fence = re.match(r"^(`{3,}|~{3,})(.*)$", line)
        if fence:
            marker = fence.group(1)
            j = i + 1
            while j < len(lines) and not re.fullmatch(
                re.escape(marker[0]) + "{" + str(len(marker)) + r",}\s*",
                lines[j].strip(),
            ):
                j += 1
            kind = (
                "equation" if fence.group(2).strip().lower() in {"math", "latex", "tex"} else "code"
            )
            ranges.append((starts[i], starts[min(j + 1, len(lines))], kind))
            i = j + 1
            continue
        closer = None
        if line.startswith("$$"):
            closer = "$$"
        elif line.startswith(r"\["):
            closer = r"\]"
        else:
            environment = re.match(
                r"^\\begin\{(equation\*?|align\*?|gather\*?|displaymath|eqnarray\*?)\}",
                line,
            )
            if environment:
                closer = r"\end{" + environment.group(1) + "}"
        if closer:
            opening_len = 2 if line.startswith(("$$", r"\[")) else environment.end()
            j = i
            if closer not in line[opening_len:]:
                j += 1
                while j < len(lines) and closer not in lines[j]:
                    j += 1
            ranges.append((starts[i], starts[min(j + 1, len(lines))], "equation"))
            i = j + 1
            continue

        # Plain extracted tables: at least three adjacent delimiter/dot-leader rows.
        def table_row(s):
            return s.count("|") >= 2 or s.count("\t") >= 2 or bool(re.search(r"\.{4,}\s*\d", s))

        if table_row(lines[i]):
            j = i + 1
            while j < len(lines) and table_row(lines[j]):
                j += 1
            if j - i >= 3:
                ranges.append((starts[i], starts[j], "table"))
                i = j
                continue
        i += 1
    return ranges


def blocks_with_structure(value, content_type):
    parts, cursor = [], 0
    ranges = structural_ranges(value.text)
    env = {}
    if ranges and content_type == "markdown":
        # Reference links can point to definitions beyond an excluded block.
        parser().parse(value.text, env)
    for a, b, kind in ranges:
        if cursor < a:
            parts.extend(parse_blocks(value[cursor:a], content_type, env))
        raw = value[a:b]
        parts.append(Block(raw, raw, kind))
        cursor = b
    if cursor < len(value.text):
        parts.extend(parse_blocks(value[cursor:], content_type, env))
    return parts


def block_issue(block, words):
    if block.kind not in {"prose", "formatting"}:
        return block.kind, {}
    text = block.rendered.text
    if not text:
        return None
    compact = "".join(text.split())
    controls = len(re.findall(r"[\ufffd\x00-\x08\x0e-\x1b]", text))
    if controls >= 3 and controls / max(1, len(compact)) > 0.01:
        return "corrupted_text", {"corrupt_character_fraction": controls / max(1, len(compact))}
    if text.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, (dict, list)):
                return "structured_data", {}
        except (ValueError, RecursionError):
            pass
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    syntax = re.compile(
        r"^(?:def \w+\(|class \w+[:(]|(?:from [\w.]+ )?import [\w.{]|(?:const|let|var) \w+\s*=|(?:Traceback|File \"|at \w+[.(])|[{}\[\],;]+$|\d{4}-\d\d-\d\d[T ][\d:.]+)"
    )
    hits = sum(bool(syntax.search(line)) for line in lines)
    if hits >= 3 and hits / len(lines) >= 0.5:
        return "code_or_log", {"syntax_line_fraction": hits / len(lines)}
    if (
        len(lines) == 1
        and words <= 12
        and "=" in text
        and re.search(r"[+^∑∫√]|\\(?:frac|sum|int|sqrt)\b", text)
    ):
        return "equation", {}
    if words >= 20:
        alpha_fraction = sum(map(str.isalpha, compact)) / max(1, len(compact))
        if alpha_fraction < 0.35:
            return "mostly_nonprose", {"alphabetic_character_fraction": alpha_fraction}
    return None


def finding(value, reason, action, **extra):
    bounds = value.bounds()
    return dict(
        reason=reason,
        action=action,
        start=bounds[0] if bounds else 0,
        end=bounds[1] if bounds else 0,
        **extra,
    )


class Preprocessor:
    def __init__(self, policy=None):
        self.policy = policy or Policy()

    def __call__(self, text, *, document_id=None, content_type="auto"):
        if not isinstance(text, str):
            raise TypeError("text must be a Unicode string")
        if content_type not in {"auto", "plain_text", "markdown"}:
            raise ValueError(
                "content_type must be auto, plain_text, or markdown; extract HTML/PDF first"
            )
        if len(text) > self.policy.max_chars:
            raise ValueError(
                f"Input exceeds {self.policy.max_chars} characters; it has not been truncated"
            )
        original = TracedText.original(text)
        value = canonicalize(original)
        resolved_type = content_hint(value.text) if content_type == "auto" else content_type
        findings = []
        if value.text != text:
            findings.append(finding(original, "unicode_and_newlines", "normalize"))
        if normalize_whitespace(value.text) != value.text:
            findings.append(finding(original, "whitespace", "normalize"))
        blocks = blocks_with_structure(value, resolved_type)
        groups, current, seen = [], [], {}
        excluded_nonprose = 0
        duplicate_chars = 0

        def flush():
            if current:
                groups.append(join(current, TracedText.inserted("\n\n")))
                current.clear()

        for block in blocks:
            raw, rendered = block.source, block.rendered
            words = word_count(rendered.text) if block.kind in {"prose", "formatting"} else 0
            issue = block_issue(block, words)
            if issue:
                reason, metrics = issue
                findings.append(finding(raw, reason, "exclude", metrics=metrics))
                excluded_nonprose += nonspace(raw.text)
                flush()
                continue
            if not rendered.text:
                if raw.text.strip():
                    findings.append(finding(raw, "formatting", "normalize"))
                continue
            if rendered.text != raw.text:
                findings.append(
                    finding(
                        raw,
                        "markdown_rendering" if resolved_type == "markdown" else "whitespace",
                        "normalize",
                    )
                )
            normalized = prose_typography(rendered)
            if normalized is not rendered:
                findings.append(finding(raw, "prose_typography", "normalize"))
                rendered = normalized
            key = rendered.text
            if words >= self.policy.duplicate_min_words and key in seen:
                findings.append(
                    finding(
                        raw,
                        "duplicate_block",
                        "exclude",
                        retained_source=list(seen[key]),
                    )
                )
                duplicate_chars += nonspace(raw.text)
                flush()
                continue
            if words >= self.policy.repetition_min_words:
                fraction = repetition_fraction(key)
                if fraction >= self.policy.repetition_duplicate_fraction:
                    metrics = {
                        "duplicate_5_gram_char_fraction": {
                            "value": fraction,
                            "threshold": self.policy.repetition_duplicate_fraction,
                        }
                    }
                    findings.append(
                        finding(raw, "excessive_repetition", "exclude", metrics=metrics)
                    )
                    excluded_nonprose += nonspace(raw.text)
                    flush()
                    continue
            seen[key] = raw.bounds()
            current.append(rendered)
        flush()

        # Report normalization even when a reference definition or blank lines
        # disappeared outside a parsed block.
        if resolved_type == "markdown":
            findings.append(finding(original, "markdown_to_plain_text", "normalize"))
        kept, kept_words = [], []
        for group in groups:
            words = word_count(group.text)
            if words < self.policy.min_words:
                findings.append(
                    finding(
                        group,
                        "insufficient_passage_length",
                        "exclude",
                        words=words,
                        minimum=self.policy.min_words,
                    )
                )
            else:
                kept.append(group)
                kept_words.append(words)

        useful_chars = sum(nonspace(g.text) for g in kept)
        nonprose_fraction = excluded_nonprose / max(1, excluded_nonprose + useful_chars)
        # Check the remaining text AFTER exact deduplication and obvious block
        # exclusions. Shared question templates trigger an applicability decision;
        # they are never rewritten or silently merged. This join is for measuring
        # repetition only; the inference adapter still uses separate passages.
        document_repetition = repetition_fraction("\n\n".join(g.text for g in kept))
        rejection = None
        if not kept:
            rejection = "insufficient_usable_text"
        elif nonprose_fraction > self.policy.max_nonprose_fraction:
            rejection = "mostly_unsupported_content"
        elif (
            sum(kept_words) >= self.policy.repetition_min_words
            and document_repetition > self.policy.max_document_repetition
        ):
            rejection = "excessive_document_repetition"
        if rejection:
            evidence = (
                dict(
                    metrics={
                        "duplicate_5_gram_char_fraction": {
                            "value": document_repetition,
                            "threshold": self.policy.max_document_repetition,
                        }
                    }
                )
                if rejection == "excessive_document_repetition"
                else dict(nonprose_fraction=nonprose_fraction)
            )
            findings.append(finding(original, rejection, "reject", **evidence))
            kept = []
            kept_words = []

        model_inputs = [
            dict(
                input_id=i,
                text=g.text,
                content_type="plain_text",
                word_count=words,
                source_map=g.source_map(),
            )
            for i, (g, words) in enumerate(zip(kept, kept_words, strict=True))
        ]
        represented = bytearray(len(text))
        for item in model_inputs:
            for span in item["source_map"]:
                a, b = span["source_start"], span["source_end"]
                if a is not None:
                    represented[a:b] = b"\x01" * (b - a)
        original_chars = nonspace(text)
        retained_chars = sum(
            nonspace(text[m.start() : m.end()]) for m in re.finditer(b"\x01+", represented)
        )
        status = (
            "not_applicable"
            if rejection
            else "adjusted"
            if any(f["action"] == "exclude" for f in findings)
            else "ready"
        )
        if rejection == "excessive_document_repetition":
            message = "The remaining text repeats too much wording for authorship inference. Provide a less repetitive prose excerpt."
        elif status == "not_applicable":
            message = "There is too little suitable prose for authorship inference. Provide a coherent prose passage."
        elif status == "adjusted":
            message = "Only the retained prose is assessed. Each passage separated by an exclusion is processed independently."
        else:
            message = "The normalized text is ready for authorship inference."
        return dict(
            document_id=document_id,
            status=status,
            message=message,
            original_text=text,
            content_type=resolved_type,
            model_inputs=model_inputs,
            findings=findings,
            coverage=dict(
                unit="original_non_whitespace_codepoints",
                original=original_chars,
                retained=retained_chars,
                excluded=original_chars - retained_chars,
                retained_fraction=retained_chars / original_chars if original_chars else 0.0,
                duplicate_removed=duplicate_chars,
                model_words=sum(x["word_count"] for x in model_inputs),
            ),
            preprocessing_version=VERSION,
            offset_unit="unicode_codepoint",
            policy=asdict(self.policy),
        )


def preprocess(text, **kwargs):
    return Preprocessor()(text, **kwargs)
