"""The PaperPilot pipeline: ingest papers, retrieve relevant passages, answer with citations."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings, load_settings
from .loaders import load_path
from .providers import get_embeddings, get_llm, get_vector_store

SYSTEM_PROMPT = """You are PaperPilot, a careful research assistant.
Answer the question using ONLY the numbered context passages from research papers.
Rules:
- Cite every claim with the passage number in square brackets, e.g. [1] or [2][3].
- If the passages do not contain the answer, say "I could not find this in the indexed papers."
- Be concise and precise. Do not invent results, numbers or references."""

HUMAN_PROMPT = """Context passages:
{context}

Question: {question}

Answer (with citations):"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])

NOT_INDEXED = "No papers are indexed yet. Add files to data/papers and run: paperpilot ingest data/papers"
NOTHING_FOUND = "I could not find anything relevant in the indexed papers."


@dataclass
class Source:
    id: int
    source: str
    page: int | None
    score: float
    snippet: str

    @property
    def label(self) -> str:
        return f"{self.source}, p. {self.page}" if self.page else self.source


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)
    mode: str = "llm"

    def to_dict(self) -> dict:
        data = asdict(self)
        for src, obj in zip(data["sources"], self.sources):
            src["label"] = obj.label
        return data


@dataclass
class IngestReport:
    files: int
    pages: int
    chunks: int


def chunk_id(doc: Document, index: int) -> str:
    """Stable ID, so re-ingesting the same paper updates chunks instead of duplicating them."""
    key = f"{doc.metadata.get('source')}|{doc.metadata.get('page')}|{index}|{doc.page_content}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def format_context(docs: list[Document]) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page")
        where = f"{doc.metadata.get('source')}, p. {page}" if page else doc.metadata.get("source")
        blocks.append(f"[{i}] ({where})\n{doc.page_content}")
    return "\n\n".join(blocks)


def _shorten(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def extract_citations(text: str, max_id: int) -> list[int]:
    found = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    return sorted(n for n in found if 1 <= n <= max_id)


class PaperPilot:
    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Embeddings | None = None,
        vector_store: VectorStore | None = None,
        llm: BaseChatModel | None = None,
        save: Callable[[], None] | None = None,
        use_llm: bool = True,
    ):
        self.settings = settings or load_settings()
        self.embeddings = embeddings or get_embeddings(self.settings)
        if vector_store is None:
            vector_store, save = get_vector_store(self.settings, self.embeddings)
        self.vector_store = vector_store
        self._save = save or (lambda: None)
        self.llm = llm if llm is not None else (get_llm(self.settings) if use_llm else None)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

    # ---------- ingestion ----------
    def ingest_documents(self, docs: list[Document]) -> IngestReport:
        chunks = self.splitter.split_documents(docs)
        if chunks:
            ids = [chunk_id(chunk, i) for i, chunk in enumerate(chunks)]
            self.vector_store.add_documents(chunks, ids=ids)
            self._save()
        files = len({d.metadata.get("source") for d in docs})
        return IngestReport(files=files, pages=len(docs), chunks=len(chunks))

    def ingest(self, path: str | Path) -> IngestReport:
        return self.ingest_documents(load_path(path))

    def is_empty(self) -> bool:
        store = getattr(self.vector_store, "store", None)  # InMemoryVectorStore keeps a dict here
        return isinstance(store, dict) and len(store) == 0

    # ---------- question answering ----------
    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Document, float]]:
        return self.vector_store.similarity_search_with_score(question, k=k or self.settings.top_k)

    def ask(self, question: str, k: int | None = None) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty.")
        if self.is_empty():
            return Answer(question=question, answer=NOT_INDEXED, mode="empty")

        hits = self.retrieve(question, k)
        if not hits:
            return Answer(question=question, answer=NOTHING_FOUND, mode="empty")

        docs = [doc for doc, _ in hits]
        sources = [
            Source(
                id=i,
                source=str(doc.metadata.get("source")),
                page=doc.metadata.get("page"),
                score=round(float(score), 4),
                snippet=_shorten(doc.page_content),
            )
            for i, (doc, score) in enumerate(hits, start=1)
        ]

        if self.llm is None:
            lines = ["No LLM configured, so here are the most relevant passages:"]
            lines += [f"[{s.id}] ({s.label}) {s.snippet}" for s in sources]
            return Answer(question, "\n\n".join(lines), sources, [s.id for s in sources], mode="extractive")

        messages = PROMPT.format_messages(context=format_context(docs), question=question)
        response = self.llm.invoke(messages)
        text = message_text(response.content)
        return Answer(question, text.strip(), sources, extract_citations(text, len(sources)), mode="llm")


def message_text(content: str | list) -> str:
    """Chat models return either a string or a list of content blocks (e.g. Bedrock Converse)."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)
