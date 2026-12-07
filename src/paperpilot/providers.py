"""Factories for embeddings, vector stores and LLMs.

Heavy or cloud-only packages are imported lazily, so you only need to install the
extras for the providers you actually use (see pyproject.toml).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore

from .config import Settings


def _missing(package: str, extra: str) -> ImportError:
    return ImportError(f"{package} is not installed. Run: pip install -e '.[{extra}]'")


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.embeddings == "bedrock":
        try:
            from langchain_aws import BedrockEmbeddings
        except ImportError as exc:
            raise _missing("langchain-aws", "aws") from exc
        return BedrockEmbeddings(model_id=settings.bedrock_embed_model_id, region_name=settings.aws_region)

    if settings.embeddings == "huggingface":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise _missing("langchain-huggingface", "local") from exc
        return HuggingFaceEmbeddings(model_name=settings.hf_embed_model)

    # "fake": deterministic random vectors. Only for tests and wiring checks;
    # retrieval results are not meaningful.
    from langchain_core.embeddings import DeterministicFakeEmbedding

    return DeterministicFakeEmbedding(size=64)


class LocalVectorStore:
    """In-memory vector store that is saved to and loaded from a JSON file."""

    def __init__(self, embeddings: Embeddings, path: str):
        self.path = Path(path)
        if self.path.exists():
            self.store = InMemoryVectorStore.load(str(self.path), embeddings)
        else:
            self.store = InMemoryVectorStore(embeddings)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store.dump(str(self.path))


def get_vector_store(settings: Settings, embeddings: Embeddings) -> tuple[VectorStore, Callable[[], None]]:
    """Return (vector_store, save). `save` persists a local index; it is a no-op for Pinecone."""
    if settings.vector_store == "pinecone":
        try:
            from langchain_pinecone import PineconeVectorStore
        except ImportError as exc:
            raise _missing("langchain-pinecone", "pinecone") from exc
        store = PineconeVectorStore(
            index_name=settings.pinecone_index_name,
            embedding=embeddings,
            pinecone_api_key=settings.pinecone_api_key,
        )
        return store, lambda: None
    local = LocalVectorStore(embeddings, settings.index_path)
    return local.store, local.save


def create_pinecone_index(settings: Settings) -> str:
    """Create the Pinecone serverless index if it does not exist yet."""
    try:
        from pinecone import Pinecone, ServerlessSpec
    except ImportError as exc:
        raise _missing("pinecone", "pinecone") from exc
    pc = Pinecone(api_key=settings.pinecone_api_key)
    existing = {index["name"] for index in pc.list_indexes()}
    if settings.pinecone_index_name in existing:
        return f"Index '{settings.pinecone_index_name}' already exists."
    pc.create_index(
        name=settings.pinecone_index_name,
        dimension=settings.pinecone_dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    return f"Created index '{settings.pinecone_index_name}' (dimension {settings.pinecone_dimension})."


def get_llm(settings: Settings) -> BaseChatModel | None:
    """Return a chat model, or None for extractive mode (no LLM)."""
    if settings.llm == "bedrock":
        try:
            from langchain_aws import ChatBedrockConverse
        except ImportError as exc:
            raise _missing("langchain-aws", "aws") from exc
        return ChatBedrockConverse(
            model_id=settings.bedrock_chat_model_id,
            region_name=settings.aws_region,
            temperature=0,
            max_tokens=800,
        )
    if settings.llm == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise _missing("langchain-ollama", "local") from exc
        return ChatOllama(model=settings.ollama_model, temperature=0)
    return None
