"""Settings read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

EMBEDDING_CHOICES = {"bedrock", "huggingface", "fake"}
VECTOR_STORE_CHOICES = {"local", "pinecone"}
LLM_CHOICES = {"bedrock", "ollama", "none"}


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


@dataclass
class Settings:
    embeddings: str = "huggingface"
    vector_store: str = "local"
    llm: str = "none"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    index_path: str = ".paperpilot/index.json"

    aws_region: str = "ap-southeast-1"
    bedrock_chat_model_id: str = "global.anthropic.claude-haiku-5-5"
    bedrock_embed_model_id: str = "amazon.titan-embed-text-v2:0"

    pinecone_api_key: str = field(default="", repr=False)
    pinecone_index_name: str = "paperpilot"
    pinecone_dimension: int = 1024

    hf_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ollama_model: str = "llama3.2"

    def validate(self) -> "Settings":
        if self.embeddings not in EMBEDDING_CHOICES:
            raise ValueError(f"PAPERPILOT_EMBEDDINGS must be one of {sorted(EMBEDDING_CHOICES)}")
        if self.vector_store not in VECTOR_STORE_CHOICES:
            raise ValueError(f"PAPERPILOT_VECTOR_STORE must be one of {sorted(VECTOR_STORE_CHOICES)}")
        if self.llm not in LLM_CHOICES:
            raise ValueError(f"PAPERPILOT_LLM must be one of {sorted(LLM_CHOICES)}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("PAPERPILOT_CHUNK_OVERLAP must be smaller than PAPERPILOT_CHUNK_SIZE")
        if self.top_k < 1:
            raise ValueError("PAPERPILOT_TOP_K must be at least 1")
        if self.vector_store == "pinecone" and not self.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is required when PAPERPILOT_VECTOR_STORE=pinecone")
        return self


def load_settings(env_file: str | None = ".env") -> Settings:
    """Build Settings from the environment. Values in a .env file are loaded first."""
    if env_file:
        load_dotenv(env_file, override=False)
    return Settings(
        embeddings=_env("PAPERPILOT_EMBEDDINGS", "huggingface").lower(),
        vector_store=_env("PAPERPILOT_VECTOR_STORE", "local").lower(),
        llm=_env("PAPERPILOT_LLM", "none").lower(),
        chunk_size=_env_int("PAPERPILOT_CHUNK_SIZE", 1000),
        chunk_overlap=_env_int("PAPERPILOT_CHUNK_OVERLAP", 150),
        top_k=_env_int("PAPERPILOT_TOP_K", 4),
        index_path=_env("PAPERPILOT_INDEX_PATH", ".paperpilot/index.json"),
        aws_region=_env("AWS_REGION", "ap-southeast-1"),
        bedrock_chat_model_id=_env("BEDROCK_CHAT_MODEL_ID", "global.anthropic.claude-haiku-5-5"),
        bedrock_embed_model_id=_env("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"),
        pinecone_api_key=_env("PINECONE_API_KEY", ""),
        pinecone_index_name=_env("PINECONE_INDEX_NAME", "paperpilot"),
        pinecone_dimension=_env_int("PINECONE_DIMENSION", 1024),
        hf_embed_model=_env("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        ollama_model=_env("OLLAMA_MODEL", "llama3.2"),
    ).validate()
