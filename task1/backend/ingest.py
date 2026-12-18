"""Document ingestion, cleaning, metadata extraction, and chunking."""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import settings


@dataclass
class DocumentRecord:
    document_id: str
    filename: str
    title: str
    document_type: str
    reference_date: str
    source_urls: List[str]
    source_label: str
    body_text: str
    raw_text: str


@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    chunk_index: int
    title: str
    document_type: str
    reference_date: str
    source_urls: List[str]
    text: str
    embedding_text: str

    def to_dict(self) -> Dict:
        return asdict(self)


def _normalize_text(text: str) -> str:
    """Normalize line endings, smart quotes/unicode, and excess whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_document_text(raw_text: str) -> tuple[str, str]:
    """Extract clean body text and source attribution label from a corpus file."""
    normalized = _normalize_text(raw_text)
    lines = normalized.split("\n")

    # Strip leading metadata header block (Document ID, Title, Document Type, Reference Date)
    body_start = 0
    header_prefixes = ("Document ID:", "Title:", "Document Type:", "Reference Date:")
    for idx, line in enumerate(lines[:10]):
        if line.startswith(header_prefixes) or line.strip() == "":
            body_start = idx + 1
        else:
            break

    body_lines = lines[body_start:]
    body_text = "\n".join(body_lines).strip()

    # Extract trailing Source URLs block so URLs don't distort semantic embeddings
    source_label = ""
    url_split = re.split(r"\n+Source URLs:\n", body_text, maxsplit=1)
    body_text = url_split[0].strip()

    source_match = re.search(r"\n+Source:\s*(.+)$", body_text)
    if source_match:
        source_label = source_match.group(1).strip()
        body_text = body_text[: source_match.start()].strip()

    return body_text, source_label


def _resolve_doc_path(data_dir: Path, rel_filename: str) -> Path:
    """Resolve document path safely even with NFC/NFD Unicode differences on macOS."""
    candidate = data_dir / rel_filename
    if candidate.exists():
        return candidate

    target_nfc = unicodedata.normalize("NFC", Path(rel_filename).name)
    docs_dir = data_dir / "documents"
    for path in docs_dir.iterdir():
        if unicodedata.normalize("NFC", path.name) == target_nfc:
            return path
    raise FileNotFoundError(f"Could not locate document file: {rel_filename}")


def load_documents(data_dir: Optional[Path] = None) -> List[DocumentRecord]:
    """Load all documents and metadata from metadata.csv."""
    base = data_dir or settings.data_dir
    metadata_path = base / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found at {metadata_path}")

    documents: List[DocumentRecord] = []
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            doc_id = row["document_id"].strip()
            rel_filename = row["filename"].strip()
            doc_path = _resolve_doc_path(base, rel_filename)
            raw_text = doc_path.read_text(encoding="utf-8")
            body_text, source_label = _parse_document_text(raw_text)
            urls = [u.strip() for u in row.get("source_urls", "").split("|") if u.strip()]

            documents.append(
                DocumentRecord(
                    document_id=doc_id,
                    filename=doc_path.name,
                    title=row["title"].strip(),
                    document_type=row["document_type"].strip(),
                    reference_date=row["reference_date"].strip(),
                    source_urls=urls,
                    source_label=source_label,
                    body_text=body_text,
                    raw_text=raw_text,
                )
            )
    return documents


def chunk_documents(
    documents: List[DocumentRecord],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> List[ChunkRecord]:
    """Split documents into overlapping chunks while preserving full metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[ChunkRecord] = []
    for doc in documents:
        split_texts = splitter.split_text(doc.body_text)
        for idx, chunk_text in enumerate(split_texts):
            chunk_id = f"{doc.document_id}_c{idx:02d}"
            # Prepend compact context header for embedding so entity/title context isn't lost
            embedding_text = f"{doc.title} ({doc.reference_date}): {chunk_text}"
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    document_id=doc.document_id,
                    chunk_index=idx,
                    title=doc.title,
                    document_type=doc.document_type,
                    reference_date=doc.reference_date,
                    source_urls=doc.source_urls,
                    text=chunk_text,
                    embedding_text=embedding_text,
                )
            )
    return chunks
