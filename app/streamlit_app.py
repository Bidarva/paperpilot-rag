"""Streamlit chat UI for PaperPilot.

Run: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from paperpilot.rag import PaperPilot

st.set_page_config(page_title="PaperPilot", page_icon="📄", layout="centered")


@st.cache_resource
def get_pilot() -> PaperPilot:
    return PaperPilot()


pilot = get_pilot()
cfg = pilot.settings

with st.sidebar:
    st.header("PaperPilot")
    st.caption("Ask questions about research papers and get answers with citations.")
    st.markdown(
        f"**Embeddings:** `{cfg.embeddings}`  \n**Vector store:** `{cfg.vector_store}`  \n**LLM:** `{cfg.llm}`"
    )
    st.divider()
    uploads = st.file_uploader("Add papers", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploads and st.button("Index papers", type="primary"):
        with st.spinner("Reading and indexing..."), tempfile.TemporaryDirectory() as tmp:
            for upload in uploads:
                (Path(tmp) / upload.name).write_bytes(upload.getvalue())
            report = pilot.ingest(tmp)
        st.success(f"Indexed {report.files} file(s), {report.pages} page(s), {report.chunks} chunk(s).")
    top_k = st.slider("Passages to retrieve", 1, 10, cfg.top_k)

st.title("📄 PaperPilot")
st.caption("A RAG assistant for cloud computing and ML research papers")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

question = st.chat_input("Ask about your papers, e.g. 'Which models are used for workload forecasting?'")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching papers..."):
            answer = pilot.ask(question, k=top_k)
        st.markdown(answer.answer)
        if answer.sources:
            with st.expander("Sources"):
                for src in answer.sources:
                    cited = " ✅ cited" if src.id in answer.cited else ""
                    st.markdown(f"**[{src.id}] {src.label}** · score {src.score}{cited}")
                    st.caption(src.snippet)
    st.session_state.history.append({"role": "assistant", "content": answer.answer})
