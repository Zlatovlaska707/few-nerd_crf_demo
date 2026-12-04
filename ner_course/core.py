"""Dependency-free label conversion, feature extraction and entity boundaries."""
import re


def to_bio(tags):
    """IO -> BIO: an entity is a maximal run of the same non-O type."""
    result, previous = [], "O"
    for tag in tags:
        result.append("O" if tag == "O" else ("I-" if tag == previous else "B-") + tag)
        previous = tag
    return result


def normalize_bio(tags):
    """Repair an orphan I tag as B; used identically at evaluation/inference."""
    result, previous = [], "O"
    for tag in tags:
        if tag.startswith("I-") and previous not in ("B-" + tag[2:], tag):
            tag = "B-" + tag[2:]
        result.append(tag)
        previous = tag
    return result


def spans(tags):
    """Return (start, exclusive end, type), preserving hyphens in fine types."""
    entities, start, kind = [], None, None
    for i, tag in enumerate(normalize_bio(tags) + ["O"]):
        if start is not None and (tag == "O" or tag.startswith("B-") or tag[2:] != kind):
            entities.append((start, i, kind))
            start, kind = None, None
        if tag != "O" and start is None:
            start, kind = i, tag[2:]
    return entities


def shape(word):
    return re.sub(r"(.)\1+", r"\1", "".join(
        "X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c
        for c in word))


def features(tokens):
    result = []
    for i, word in enumerate(tokens):
        row = {"bias": 1.0, "lower": word.lower(), "shape": shape(word),
               "title": word.istitle(), "upper": word.isupper(), "digit": word.isdigit(),
               "hyphen": "-" in word, "prefix2": word[:2].lower(),
               "suffix2": word[-2:].lower(), "suffix3": word[-3:].lower(),
               "BOS": i == 0, "EOS": i == len(tokens) - 1}
        for offset in (-2, -1, 1, 2):
            j = i + offset
            if 0 <= j < len(tokens):
                other = tokens[j]
                row.update({f"{offset}:lower": other.lower(),
                            f"{offset}:title": other.istitle(),
                            f"{offset}:shape": shape(other)})
        result.append(row)
    return result


def tokenize(text):
    """Simple English tokenizer; offsets always refer to the original text."""
    matches = list(re.finditer(r"\w+(?:[-']\w+)*|[^\w\s]", text))
    return [m.group() for m in matches], [(m.start(), m.end()) for m in matches]
