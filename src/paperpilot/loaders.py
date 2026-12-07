"""Load papers (PDF, TXT, MD) into LangChain Documents with source and page metadata."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


def _clean(text: str) -> str:
    # Join words broken across lines ("forecast-\ning" -> "forecasting"), but keep real
    # hyphens such as "VMD-\nTCN", then squeeze whitespace.
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    return " ".join(text.split())


def load_pdf(path: Path) -> list[Document]:
    """One Document per page, so answers can cite page numbers."""
    reader = PdfReader(str(path))
    docs: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            docs.append(Document(page_content=text, metadata={"source": path.name, "page": page_number}))
    if not docs:
        logger.warning("No extractable text in %s (is it a scanned PDF?)", path.name)
    return docs


def load_text(path: Path) -> list[Document]:
    text = _clean(path.read_text(encoding="utf-8", errors="ignore"))
    # No "page" key for plain text: some vector stores (e.g. Pinecone) reject null metadata.
    return [Document(page_content=text, metadata={"source": path.name})] if text else []


def load_file(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".txt", ".md"}:
        return load_text(path)
    raise ValueError(f"Unsupported file type: {path.name}")


def load_path(path: str | Path) -> list[Document]:
    """Load a single file, or every supported file in a folder (recursively)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        return load_file(path)
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    files = [p for p in files if p.name.lower() != "readme.md"]
    docs: list[Document] = []
    for file in files:
        try:
            docs.extend(load_file(file))
        except Exception as exc:  # keep going if one file is broken
            logger.error("Skipping %s: %s", file.name, exc)
    return docs
