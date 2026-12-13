"""Project character labels onto the passages retained by preprocessing."""


def prepare_record(record, processor):
    """Dataset/CLI adapter. Optional annotations are applied only after filtering."""
    result = processor(
        record["text"],
        document_id=record.get("document_id"),
        content_type=record.get("content_type", "auto"),
    )
    if "metadata" in record:
        result["metadata"] = record["metadata"]
    if "annotations" in record:
        mapped = remap_annotations(result, record["annotations"])
        result["annotations"] = mapped
        counts = {}
        for item in mapped:
            for label, count in item["labeled_nonspace_chars"].items():
                counts[label] = counts.get(label, 0) + count
        total = sum(counts.values())
        unlabeled = sum(item["unlabeled_nonspace_chars"] for item in mapped)
        result["label_summary"] = dict(
            scope="retained_labeled_text",
            counts=counts,
            fractions={k: v / total for k, v in counts.items()},
            unlabeled_nonspace_chars=unlabeled,
            labeled_fraction=total / (total + unlabeled) if total + unlabeled else 0.0,
        )
    return result


def remap_annotations(result, spans):
    """Map source labels after preprocessing. Labels never enter the preprocessor.

    Input spans are {start, end, label}, non-overlapping and half-open. Unicode
    normalization can merge source characters with different labels; those output
    characters receive label=None and must be masked in the training loss.
    """
    n = len(result["original_text"])
    source_labels = [None] * n
    occupied = bytearray(n)
    for span in spans:
        a, b = span["start"], span["end"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= n:
            raise ValueError("Invalid source annotation range")
        if any(occupied[a:b]):
            raise ValueError("Overlapping source annotations")
        if not isinstance(span["label"], str):
            raise ValueError("Source annotation labels must be strings")
        source_labels[a:b] = [span["label"]] * (b - a)
        occupied[a:b] = b"\x01" * (b - a)
    outputs = []
    for item in result["model_inputs"]:
        labels = [None] * len(item["text"])
        for mapping in item["source_map"]:
            a, b = mapping["start"], mapping["end"]
            s, e = mapping["source_start"], mapping["source_end"]
            if s is None:
                continue
            if mapping["kind"] == "linear":
                labels[a:b] = source_labels[s:e]
            else:
                values = set(source_labels[s:e])
                label = next(iter(values)) if len(values) == 1 else None
                labels[a:b] = [label] * (b - a)
        mapped, counts = [], {}
        for i, label in enumerate(labels):
            if mapped and mapped[-1]["label"] == label:
                mapped[-1]["end"] = i + 1
            else:
                mapped.append(dict(start=i, end=i + 1, label=label))
            if label is not None and not item["text"][i].isspace():
                counts[label] = counts.get(label, 0) + 1
        total = sum(counts.values())
        unlabeled = sum(
            label is None and not char.isspace()
            for char, label in zip(item["text"], labels, strict=True)
        )
        outputs.append(
            dict(
                input_id=item["input_id"],
                spans=mapped,
                labeled_nonspace_chars=counts,
                label_fractions={k: v / total for k, v in counts.items()},
                unlabeled_nonspace_chars=unlabeled,
            )
        )
    return outputs


def original_coordinates(item, original):
    """A renderer can reinsert identical whitespace between otherwise untouched text runs."""
    return item["text"] == original and all(
        (m["kind"] == "linear" and m["source_start"] == m["start"] and m["source_end"] == m["end"])
        or (m["kind"] == "inserted" and original[m["start"] : m["end"]].isspace())
        for m in item["source_map"]
    )
