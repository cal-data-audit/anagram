"""Extract visible prose from generated passages and their human evidence."""

import re
import unicodedata
from html.parser import HTMLParser

from markdown_it import MarkdownIt

from ..preprocessing.pipeline import content_hint, structural_ranges

_BLOCK = set(
    "article aside blockquote br dd div dl dt h1 h2 h3 h4 h5 h6 hr li ol p section ul".split()
)
_SKIP = set(
    "audio canvas figure footer form gallery head iframe map math nav noscript pre "
    "references script source style svg syntaxhighlight table template video".split()
)
_VOID = set("area base br col embed hr img input link meta param source track wbr".split())
_HTML_WRAPPER = re.compile(r"^\s*<(?:p|blockquote|pre|div|h[1-6]|ul|ol|table|hr|br)\b", re.I)
_HTML_END = re.compile(r"</(?:p|blockquote|pre|div|h[1-6]|ul|ol|table)>\s*$", re.I)
_URL = re.compile(r"(?i)\b(?:https?://|ftp://|www\.)[^\s<>\[\]{}]+")
_STRUCTURE = re.compile(r"```|~~~|\$\$|\\(?:\[|begin\{)|\||\t|\.{4}")
_MD = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])


class _HTMLText(HTMLParser):
    """Stream fragments without limiting document size or constructing a DOM."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.pieces = []
        self.skip = []

    def handle_starttag(self, tag, attrs):
        if self.skip:
            if tag == self.skip[-1]:
                self.skip.append(tag)
            return
        attrs = dict(attrs)
        if tag in _SKIP or "hidden" in attrs or attrs.get("aria-hidden") == "true":
            self.pieces.append("\n\n")
            if tag not in _VOID:
                self.skip.append(tag)
        elif tag in _BLOCK:
            self.pieces.append("\n\n")

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip[-1]:
                self.skip.pop()
        elif tag in _BLOCK:
            self.pieces.append("\n\n")

    def handle_data(self, data):
        if not self.skip:
            self.pieces.append(data)


def _html_text(body):
    parser = _HTMLText()
    parser.feed(body)
    parser.close()
    return "".join(parser.pieces)


def _markdown_text(body):
    pieces = []
    in_table = False
    for token in _MD.parse(body):
        if token.type in {"table_open", "table_close"}:
            in_table = token.type == "table_open"
        elif token.type == "html_block" and not in_table:
            pieces.extend(("\n\n", _html_text(token.content), "\n\n"))
        elif token.type == "inline" and not in_table:
            pieces.append("\n\n")
            for inline in token.children:
                if inline.type in {"text", "code_inline"}:
                    pieces.append(inline.content)
                elif inline.type in {"softbreak", "hardbreak"}:
                    pieces.append("\n")
                elif inline.type == "html_inline" and re.fullmatch(
                    r"<br\s*/?>", inline.content, re.I
                ):
                    pieces.append("\n")
    return "".join(pieces)


def document_text(body: str | None) -> str:
    """Render document prose, preserving section order and inline link labels."""
    if not body:
        return ""
    text = unicodedata.normalize("NFC", body)
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if _HTML_WRAPPER.match(text) and _HTML_END.search(text):
        text = _html_text(text)
    else:
        if _STRUCTURE.search(text):
            parts, end = [], 0
            for start, stop, _ in structural_ranges(text):
                parts.extend((text[end:start], "\n\n"))
                end = stop
            if parts:
                text = "".join(parts) + text[end:]
        if content_hint(text) == "markdown":
            text = _markdown_text(text)
    if "://" in text or "www." in text.lower():
        text = _URL.sub("", text)
    if "\n" in text:
        text = re.sub(r"\n(?:[ \t]*\n)+", "\n\n", text)
    return text.strip()
