import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore

from paperpilot.config import Settings
from paperpilot.rag import PaperPilot


@pytest.fixture
def settings(tmp_path):
    return Settings(embeddings="fake", vector_store="local", llm="none",
                    chunk_size=200, chunk_overlap=20, top_k=3,
                    index_path=str(tmp_path / "index.json")).validate()


@pytest.fixture
def make_pilot(settings):
    def _make(responses=None):
        embeddings = DeterministicFakeEmbedding(size=32)
        llm = FakeListChatModel(responses=responses) if responses else None
        return PaperPilot(settings, embeddings=embeddings,
                          vector_store=InMemoryVectorStore(embeddings), llm=llm, use_llm=False)
    return _make
