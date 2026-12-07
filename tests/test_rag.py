import pytest
from langchain_core.documents import Document

from paperpilot.config import Settings
from paperpilot.rag import NOT_INDEXED, PaperPilot, extract_citations, message_text

DOCS = [
    Document(page_content="Split conformal prediction gives calibrated intervals. " * 10,
             metadata={"source": "conformal.pdf", "page": 2}),
    Document(page_content="A TCN-BiLSTM model learns temporal patterns in CPU usage.",
             metadata={"source": "forecasting.pdf", "page": 5}),
]


def test_empty_index_gives_helpful_message(make_pilot):
    answer = make_pilot().ask("What is conformal prediction?")
    assert answer.mode == "empty" and answer.answer == NOT_INDEXED


def test_ingest_counts_files_pages_and_chunks(make_pilot):
    report = make_pilot().ingest_documents(DOCS)
    assert report.files == 2 and report.pages == 2 and report.chunks >= 2


def test_reingest_does_not_duplicate_chunks(make_pilot):
    pilot = make_pilot()
    pilot.ingest_documents(DOCS)
    size = len(pilot.vector_store.store)
    pilot.ingest_documents(DOCS)
    assert len(pilot.vector_store.store) == size


def test_extractive_mode_returns_passages_with_sources(make_pilot):
    pilot = make_pilot()
    pilot.ingest_documents(DOCS)
    answer = pilot.ask("conformal prediction", k=2)
    assert answer.mode == "extractive"
    assert len(answer.sources) == 2
    assert all(s.label.endswith(f"p. {s.page}") for s in answer.sources)


def test_llm_mode_extracts_valid_citations_only(make_pilot):
    pilot = make_pilot(responses=["It gives calibrated intervals [1]. Unrelated [9]."])
    pilot.ingest_documents(DOCS)
    answer = pilot.ask("What does conformal prediction give?", k=2)
    assert answer.mode == "llm"
    assert answer.cited == [1]


def test_empty_question_is_rejected(make_pilot):
    with pytest.raises(ValueError):
        make_pilot().ask("   ")


def test_local_index_is_saved_and_reloaded(settings):
    first = PaperPilot(settings, use_llm=False)
    first.ingest_documents(DOCS)
    second = PaperPilot(settings, use_llm=False)
    assert not second.is_empty()


def test_helpers():
    assert extract_citations("a [1] b [2][2] c [7]", max_id=3) == [1, 2]
    assert message_text([{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]) == "Hi there"


@pytest.mark.parametrize("kwargs", [
    {"embeddings": "openai"},
    {"chunk_size": 100, "chunk_overlap": 100},
    {"vector_store": "pinecone", "pinecone_api_key": ""},
])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs).validate()
