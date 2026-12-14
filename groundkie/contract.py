"""Serialization and normalization functions used by the released scorer."""
from __future__ import annotations

import unicodedata
from typing import Iterable, Sequence


STATES = ("PRESENT", "ABSENT", "UNREADABLE")


def normalize_primary(text: str) -> str:
    """CORD-adapter field normalizer (frozen in docs/CORD-ADAPTER.md): NFKC, casefold,
    and deletion of all whitespace.  All CORD header fields are amounts/counts and the
    line-item cells are short strings whose gold tokenization ("1 x") and OCR spacing
    ("1x") differ only in whitespace.  Strict raw-string equality is reported separately."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def serialize(ids: Iterable[str], units: Sequence[dict]) -> str:
    """Serialize a set of unit IDs in the document's fixed reading order."""
    ids = list(ids)
    if len(ids) != len(set(ids)):
        raise ValueError("repeated source ID")
    selected = set(ids)
    known = {u["id"] for u in units}
    if not selected <= known:
        raise ValueError("unknown source ID")
    pieces: list[str] = []
    prev = None
    for u in sorted((u for u in units if u["id"] in selected), key=lambda u: u["order"]):
        adjacent = (prev is not None and prev["run"] == u["run"] and prev["end"] == u["start"])
        if prev is not None and not adjacent:
            pieces.append(" ")
        pieces.append(u["text"])
        prev = u
    return "".join(pieces)
