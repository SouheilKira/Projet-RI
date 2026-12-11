"""Parser for the MEDLINE test collection (original SMART file formats).

MED.ALL / MED.QRY      .I <id>        start of a record
                       .W             start of its text (until the next .I)
MED.REL                <query id> 0 <document id> <relevance>
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from . import config

# Markers must fill the whole line: abstracts contain lines starting with "."
_ID_LINE = re.compile(r"\.I\s+(\d+)\s*")
_TEXT_LINE = re.compile(r"\.W\s*")

# Accepted file names (compared case-insensitively).  The Glasgow page lists
# the query file as med.que, the lab sheet calls it MED.QRY.
DOCUMENT_FILES = ("MED.ALL",)
QUERY_FILES = ("MED.QRY", "MED.QUE")
QREL_FILES = ("MED.REL",)


class DataError(Exception):
    """A data file is missing or does not have the expected format."""


@dataclass(frozen=True)
class Dataset:
    documents: dict[int, str]
    queries: dict[int, str]
    qrels: dict[int, frozenset[int]]     # query id -> relevant document ids
    checksums: dict[str, str]            # file name -> SHA-256

    @property
    def judgment_count(self) -> int:
        return sum(len(docs) for docs in self.qrels.values())


def find_file(data_dir: Path, names: tuple[str, ...]) -> Path:
    """Return the first file in ``data_dir`` matching one of ``names``."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise DataError(f"Data folder not found: {data_dir}")
    present = {p.name.lower(): p for p in data_dir.iterdir() if p.is_file()}
    for name in names:
        if name.lower() in present:
            return present[name.lower()]
    raise DataError(
        f"Missing file {' or '.join(names)} in {data_dir}. Download med.tar.gz "
        "from http://ir.dcs.gla.ac.uk/resources/test_collections/medl/ and "
        "extract it there."
    )


def parse_smart_file(path: Path) -> dict[int, str]:
    """Parse a ``.I`` / ``.W`` file into ``{record id: text}``."""
    records: dict[int, list[str]] = {}
    current: int | None = None
    in_text = False
    with open(path, encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.rstrip()
            marker = _ID_LINE.fullmatch(line)
            if marker:
                current = int(marker.group(1))
                if current in records:
                    raise DataError(f"{path}:{number}: duplicate id {current}")
                records[current] = []
                in_text = False
            elif _TEXT_LINE.fullmatch(line):
                if current is None:
                    raise DataError(f"{path}:{number}: .W before any .I")
                in_text = True
            elif in_text:
                records[current].append(line)
            elif line.strip():
                raise DataError(f"{path}:{number}: unexpected line {line!r}")
    if not records:
        raise DataError(f"{path}: no '.I' record found")
    return {key: "\n".join(lines).strip() for key, lines in records.items()}


def parse_qrels(path: Path) -> dict[int, frozenset[int]]:
    """Parse MED.REL into ``{query id: relevant document ids}``."""
    relevant: dict[int, set[int]] = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            fields = line.split()
            if not fields:
                continue
            try:
                query_id, _, doc_id, relevance = (int(f) for f in fields)
            except ValueError as error:
                raise DataError(
                    f"{path}:{number}: expected 'query 0 document relevance'"
                ) from error
            docs = relevant.setdefault(query_id, set())
            if relevance > 0:
                docs.add(doc_id)
    return {query: frozenset(docs) for query, docs in relevant.items()}


def load_dataset(data_dir: Path = config.DATA_DIR) -> Dataset:
    """Load documents, queries and judgments and check that the IDs agree."""
    paths = [find_file(data_dir, names)
             for names in (DOCUMENT_FILES, QUERY_FILES, QREL_FILES)]
    documents = parse_smart_file(paths[0])
    queries = parse_smart_file(paths[1])
    qrels = parse_qrels(paths[2])

    unknown_queries = set(qrels) - set(queries)
    if unknown_queries:
        raise DataError(f"Judgments for unknown queries: {sorted(unknown_queries)}")
    unknown_docs = set().union(*qrels.values()) - set(documents) if qrels else set()
    if unknown_docs:
        raise DataError(f"Judgments for unknown documents: {sorted(unknown_docs)}")

    checksums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    # A query without any judgment keeps an empty relevant set.
    qrels = {q: qrels.get(q, frozenset()) for q in queries}
    return Dataset(documents, queries, qrels, checksums)
