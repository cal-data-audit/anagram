def cursor_prefix(events):
    """Replay UTF-16 Quill operations up to the first query, retaining an intact native starter."""
    if (
        len(events) < 2
        or events[0]["eventName"] != "system-initialize"
        or events[-1]["eventName"] != "suggestion-get"
    ):
        return None
    starter = events[0]["currentDoc"].rstrip("\n")
    raw = bytearray(events[0]["currentDoc"].encode("utf-16-le"))
    start = len(starter.encode("utf-16-le")) // 2
    for event in events[1:-1]:
        name = event["eventName"]
        if name.startswith("suggestion-") or name == "system-initialize":
            return None
        if name not in ("text-insert", "text-delete"):
            continue
        if event["eventSource"] != "user":
            return None
        pos = 0
        for op in event["textDelta"]["ops"]:
            if "retain" in op:
                pos += op["retain"]
            elif pos < start:
                return None
            elif isinstance(op.get("insert"), str):
                chunk = op["insert"].encode("utf-16-le")
                raw[pos * 2 : pos * 2] = chunk
                pos += len(chunk) // 2
            elif "delete" in op and pos + op["delete"] <= len(raw) // 2:
                del raw[pos * 2 : (pos + op["delete"]) * 2]
            else:
                return None
            if pos > len(raw) // 2:
                return None
    cursor = events[-1].get("currentCursor")
    if not isinstance(cursor, int) or not start <= cursor <= len(raw) // 2:
        return None
    text = raw.decode("utf-16-le")
    if not text.startswith(starter) or raw[cursor * 2 :].decode("utf-16-le").strip():
        return None
    before = raw[start * 2 : cursor * 2].decode("utf-16-le").lstrip()
    # A continuation may begin a new word here. Mid-word completions require a different assembly contract.
    if not before or (not before[-1].isspace() and before[-1] not in ".!?,:;…"):
        return None
    return (starter, before) if starter.strip() and before else None


def inline_text(el):
    if el.tag == "pb" or (el.tag == "note" and el.get("orig") is None):
        return ""
    return (el.text or "") + "".join(
        inline_text(ch) + (ch.tail or "") for ch in el if isinstance(ch.tag, str)
    )


def reading_text(el):
    paragraphs = []
    buf = [el.text or ""]

    def flush():
        paragraph = " ".join("".join(buf).split())
        if paragraph:
            paragraphs.append(paragraph)
        buf.clear()

    for child in el:
        if child.tag == "p":
            flush()
            buf.append(inline_text(child))
            flush()
        elif isinstance(child.tag, str) and child.tag not in ("head", "note", "pb"):
            buf.append(inline_text(child))
        buf.append(child.tail or "")
    flush()
    return "\n\n".join(paragraphs)
