"""Render CommonMark while tracking source positions.

The inline adapter follows markdown-it-py's tokenization loop and attaches source
positions before its emphasis postprocessor runs. Text-token merging is disabled
so those positions survive. The parser remains responsible for syntax decisions.
"""

import re
from dataclasses import dataclass

from markdown_it import MarkdownIt
from markdown_it.parser_inline import ParserInline
from markdown_it.rules_inline.state_inline import StateInline

from .trace import TracedText, join, whitespace


class PositionedState(StateInline):
    pending_start = None

    def pushPending(self):
        start = self.pending_start
        content = self.pending
        token = super().pushPending()
        start = self.pos - len(content) if start is None else start
        token.meta["source"] = (start, start + len(content))
        self.pending_start = None
        return token


class PositionedInline(ParserInline):
    def parse(self, src, md, env, tokens):
        state = PositionedState(src, md, env, tokens)
        self.tokenize(state)
        for rule in self.ruler2.getRules(""):
            rule(state)
        return state.tokens

    def tokenize(self, state):
        rules = self.ruler.getRules("")
        end = state.posMax
        while state.pos < end:
            start, before = state.pos, len(state.tokens)
            ok = False
            if not state.pending:
                state.pending_start = start
            if state.level < state.md.options["maxNesting"]:
                for rule in rules:
                    if rule(state, False):
                        ok = True
                        break
            if not ok:
                state.pending += state.src[state.pos]
                state.pos += 1
            marker_pos = start
            for token in state.tokens[before:]:
                if "source" in token.meta:
                    continue
                if token.type == "text" and token.content in ("*", "_", "~", "~~"):
                    token.meta["source"] = (marker_pos, marker_pos + len(token.content))
                    marker_pos += len(token.content)
                else:
                    token.meta["source"] = (start, state.pos)
            # A rule can flush pending text and start a fresh pending suffix.
            if state.pending and state.pending_start is None:
                state.pending_start = state.pos - len(state.pending)
        if state.pending:
            state.pushPending()


def parser():
    md = MarkdownIt("commonmark", {"html": True})
    md.inline = PositionedInline()
    md.inline.ruler2.disable("fragments_join")
    md.core.ruler.disable("text_join")
    md.enable(["table", "strikethrough"])
    return md


@dataclass
class Block:
    source: TracedText
    rendered: TracedText
    kind: str = "prose"


def inline_source(raw, content):
    """Block token line maps bound this search to the actual physical source lines."""
    raw_lines = re.findall(r"[^\n]*\n|[^\n]+$", raw.text)
    wanted = content.split("\n")
    result, offset, line_index = [], 0, 0
    for i, line in enumerate(wanted):
        found = False
        while line_index < len(raw_lines):
            physical = raw_lines[line_index]
            location = physical.find(line) if line else len(physical.rstrip("\n"))
            mapped = None
            if location >= 0:
                mapped = raw[offset + location : offset + location + len(line)]
            elif line.startswith(" ") and "\t" in physical:
                # CommonMark can partially consume a tab when removing list indentation.
                # Recover the remaining display spaces from the same source tab.
                body = line.lstrip(" ")
                at = physical.find(body) if body else -1
                if at >= 0:
                    prefix = []
                    column = 0
                    for j, char in enumerate(physical[:at]):
                        width = 4 - column % 4 if char == "\t" else 1
                        piece = raw[offset + j : offset + j + 1]
                        prefix.append(piece.replacement(" " * width) if char == "\t" else piece)
                        column += width
                    expanded = join(prefix)
                    indent = len(line) - len(body)
                    if expanded.text.endswith(" " * indent):
                        mapped = expanded[-indent:] + raw[offset + at : offset + at + len(body)]
            if mapped is not None:
                result.append(mapped)
                if i < len(wanted) - 1:
                    newline = physical.find("\n")
                    result.append(
                        raw[offset + newline : offset + newline + 1]
                        if newline >= 0
                        else TracedText.inserted("\n")
                    )
                offset += len(physical)
                line_index += 1
                found = True
                break
            offset += len(physical)
            line_index += 1
        if not found:
            raise ValueError("Cannot map parsed Markdown content to its source lines")
    return join(result)


def render_inline(tokens, source):
    parts = []
    for token in tokens:
        a, b = token.meta.get("source", (0, 0))
        raw = source[a:b]
        if token.type in ("softbreak", "hardbreak"):
            pos = raw.text.find("\n")
            parts.append(raw[pos : pos + 1] if pos >= 0 else raw.replacement("\n"))
        elif token.type == "code_inline":
            body = raw[len(token.markup) : -len(token.markup)]
            body = body.substitute("\n", " ")
            if body.text.startswith(" ") and body.text.endswith(" ") and body.text.strip():
                body = body[1:-1]
            parts.append(body)
        elif token.type == "image":
            # Alt text is authored text. Its parsed children have coordinates
            # relative to the image label, not the surrounding paragraph.
            label = raw[2 : 2 + len(token.content)]
            parts.append(render_inline(token.children or [], label))
        elif token.type in ("text", "text_special") and token.content:
            if token.info == "entity":
                parts.append(raw.replacement(token.content))
            else:
                location = raw.text.find(token.content)
                if location >= 0:
                    parts.append(raw[location : location + len(token.content)])
                else:
                    # CommonMark may replace invalid code points or decode escapes.
                    parts.append(raw.replacement(token.content))
        elif token.type == "html_inline" and re.fullmatch(r"<br\s*/?>", token.content, re.I):
            parts.append(raw.replacement("\n"))
        # Formatting, link destinations, and inline HTML tags produce no model text.
    return join(parts)


def parse_blocks(value, content_type, env=None):
    if content_type == "plain_text":
        parts = []
        start = 0
        for match in re.finditer(r"\n[ \t]*\n+", value.text):
            if value.text[start : match.start()].strip():
                raw = value[start : match.start()]
                parts.append(Block(raw, whitespace(raw)))
            start = match.end()
        if value.text[start:].strip():
            raw = value[start:]
            parts.append(Block(raw, whitespace(raw)))
        return parts

    md = parser()
    tokens = md.parse(value.text, {} if env is None else dict(env))
    starts = [0]
    for match in re.finditer("\n", value.text):
        starts.append(match.end())
    starts.append(len(value.text))
    blocks, skip_to = [], -1
    list_stack = []
    pending_number = None
    for token in tokens:
        if token.type == "ordered_list_open":
            list_stack.append(int(token.attrGet("start") or 1))
        elif token.type == "bullet_list_open":
            list_stack.append(None)
        elif token.type in {"ordered_list_close", "bullet_list_close"}:
            list_stack.pop()
        elif token.type == "list_item_open":
            pending_number = list_stack[-1] if list_stack else None
            if pending_number is not None:
                list_stack[-1] += 1
        if token.map is None:
            continue
        a, b = token.map
        if a < skip_to:
            continue
        raw = value[starts[a] : starts[b]]
        if token.type in ("fence", "code_block", "table_open", "html_block"):
            kind = {
                "fence": "code",
                "code_block": "code",
                "table_open": "table",
                "html_block": "raw_html",
            }[token.type]
            if token.type == "fence" and token.info.strip().lower() in {
                "math",
                "latex",
                "tex",
            }:
                kind = "equation"
            blocks.append(Block(raw, raw, kind))
            skip_to = b
        elif token.type == "inline":
            body = inline_source(raw, token.content)
            rendered = render_inline(token.children or [], body)
            if pending_number is not None:
                # Preserve the actual written number if present; CommonMark list
                # numbering is a display convention, not a license to rewrite it.
                m = re.search(r"(?:^|>\s*)(\d+[.)])\s+", raw.text)
                prefix = (
                    raw[m.start(1) : m.end(1)]
                    if m
                    else TracedText.inserted(str(pending_number) + ".")
                )
                rendered = prefix + TracedText.inserted(" ") + rendered
                pending_number = None
            blocks.append(Block(raw, whitespace(rendered)))
        elif token.type == "hr":
            blocks.append(Block(raw, TracedText.inserted(""), "formatting"))
    return blocks
