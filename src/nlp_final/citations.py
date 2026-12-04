"""Frozen deterministic sentence/citation mapping with original answer offsets."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from nlp_final.models import JsonObject

_REFERENCE = re.compile(r"\[(\d+)\]")
_ABBREVIATION = re.compile(
    r"\b(?:Dr|Mr|Ms|Mrs|Prof|Sr|Jr|St|Mt|vs|etc|Inc|Ltd|Co|Corp|No|Fig|"
    r"U\.S|U\.K|e\.g|i\.e)\.$",
    re.IGNORECASE,
)
_NAME_INITIAL = re.compile(r"\b[A-Z][a-z]+ [A-Z]\.$")
_MULTI_INITIALISM = re.compile(r"(?:\b[A-Z]\.){2,}$", re.IGNORECASE)
_CLOSERS = frozenset("\"'”’)]}")
_SENTENCE_START_V1 = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\"'“‘(")
_SENTENCE_START_V2 = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789\"'“‘("
)


def strip_citations(text: str, *, version: str = "v2") -> str:
    if version == "v1":
        text = _REFERENCE.sub("", text)
        return re.sub(r"\s+([.!?,;:])", r"\1", text).strip()
    if version != "v2":
        raise ValueError("Unknown citation parser version")
    # A separating space prevents an inline marker from fusing adjacent lexical
    # tokens (for example, ``A[1]B`` must not become ``AB``).
    text = _REFERENCE.sub(" ", text)
    text = re.sub(r"[ \t]+([.!?,;:])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"[ \t]*\n[ \t]*", "\n", text).strip()


def _sentence_cuts(text: str, *, version: str = "v2") -> list[int]:
    """Return deterministic cuts while preserving citations and source offsets."""
    if version not in {"v1", "v2"}:
        raise ValueError("Unknown citation parser version")
    sentence_start = _SENTENCE_START_V1 if version == "v1" else _SENTENCE_START_V2
    cuts = [0]
    unit_start = 0
    index = 0
    while index < len(text):
        if text[index] == "\n":
            end = index + 1
            while end < len(text) and text[end] == "\n":
                end += 1
            cuts.append(end)
            unit_start = end
            index = end
            continue
        if text[index] not in ".!?":
            index += 1
            continue
        if (
            text[index] == "."
            and index > 0
            and index + 1 < len(text)
            and text[index - 1].isdigit()
            and text[index + 1].isdigit()
        ):
            index += 1
            continue

        end = index + 1
        while end < len(text) and text[end] in _CLOSERS:
            end += 1
        saw_space = False
        while end < len(text):
            while end < len(text) and text[end] in " \t":
                saw_space = True
                end += 1
            citation = _REFERENCE.match(text, end)
            if citation is None:
                break
            end = citation.end()
            while end < len(text) and text[end] in _CLOSERS:
                end += 1

        prefix = strip_citations(text[unit_start : index + 1], version=version).rstrip()
        abbreviation = text[index] == "." and (
            _ABBREVIATION.search(prefix)
            or _NAME_INITIAL.search(prefix)
            or (version == "v2" and _MULTI_INITIALISM.search(prefix))
        )
        if saw_space and end < len(text) and text[end] in sentence_start and not abbreviation:
            cuts.append(end)
            unit_start = end
            index = end
        else:
            index += 1
    cuts.append(len(text))
    return list(dict.fromkeys(cuts))


@dataclass(frozen=True)
class CitationUnit:
    statement: str
    citation_ids: tuple[int, ...]
    source_start: int
    source_end: int
    source_text: str

    def to_dict(self) -> JsonObject:
        return asdict(self)


def parse_citation_units(text: str, *, version: str = "v2") -> list[CitationUnit]:
    cuts = _sentence_cuts(text, version=version)
    units = []
    for start, end in zip(cuts, cuts[1:]):
        raw = text[start:end]
        left, right = start + len(raw) - len(raw.lstrip()), end - (len(raw) - len(raw.rstrip()))
        source = text[left:right]
        statement = strip_citations(source, version=version)
        if statement:
            units.append(
                CitationUnit(
                    statement,
                    tuple(dict.fromkeys(int(value) for value in _REFERENCE.findall(source))),
                    left,
                    right,
                    source,
                )
            )
    return units


def has_malformed_citations(text: str) -> bool:
    return bool(re.search(r"[\[\]]", _REFERENCE.sub("", text)))
