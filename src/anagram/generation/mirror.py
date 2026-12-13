import re
from collections import defaultdict

COPY_NGRAM_WORDS = 10

MIN_COPIED_WORDS = 50

MIN_COPIED_FRACTION = 0.5


def word_ngrams(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    starts = defaultdict(list)
    for i in range(len(words) - COPY_NGRAM_WORDS + 1):
        starts[tuple(words[i : i + COPY_NGRAM_WORDS])].append(i)
    return len(words), starts


def covered_words(starts, n):
    covered = bytearray(n)
    for i in starts:
        covered[i : i + COPY_NGRAM_WORDS] = b"\x01" * COPY_NGRAM_WORDS
    return covered.count(1)


def substantial_copy(source, target):
    sn, si = source
    tn, ti = word_ngrams(target)
    common = si.keys() & ti.keys()
    sc = covered_words((i for g in common for i in si[g]), sn)
    tc = covered_words((i for g in common for i in ti[g]), tn)
    return (sc >= MIN_COPIED_WORDS and sc >= MIN_COPIED_FRACTION * sn) or (
        tc >= MIN_COPIED_WORDS and tc >= MIN_COPIED_FRACTION * tn
    )
