# 📄 PaperPilot

**A retrieval-augmented generation (RAG) assistant that answers questions about research papers, with citations to the exact paper and page.**

[![CI](https://github.com/Bidarva/paperpilot-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Bidarva/paperpilot-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

I built PaperPilot to speed up literature review for my Master's research on cloud workload forecasting. Drop in PDFs, ask a question, and get a short answer where every claim points back to a numbered source (`[1] paper.pdf, p. 4`).

Tech: **LangChain · AWS Bedrock · Pinecone · FastAPI · Streamlit**

---

## Features

- **Cited answers:** every claim is linked to a numbered passage with file name and page number
- **Grounded by design:** the model must answer only from retrieved passages, and say so when the answer is not in the papers
- **Swappable components:** choose embeddings, vector store and LLM in `.env`, no code changes

  | Component | Cloud | Free / local |
  |---|---|---|
  | Embeddings | AWS Bedrock (Titan Text Embeddings v2) | HuggingFace `all-MiniLM-L6-v2` |
  | Vector store | Pinecone (serverless) | Local index saved to disk |
  | LLM | AWS Bedrock (Claude) | Ollama, or **no LLM** (returns best passages) |

- **Three interfaces:** CLI, REST API (FastAPI) and a chat UI (Streamlit)
- **Safe re-indexing:** stable chunk IDs, so indexing the same paper twice updates it instead of duplicating it
- **Tested:** unit and API tests run in CI on every push, using fake models (no API keys needed)

## How it works

```mermaid
flowchart LR
    A[PDF / TXT / MD papers] --> B[Load pages<br/>keep file + page]
    B --> C[Split into chunks<br/>1000 chars, 150 overlap]
    C --> D[Embed<br/>Bedrock Titan / MiniLM]
    D --> E[(Vector store<br/>Pinecone / local)]
    Q[Question] --> F[Embed question]
    F --> E
    E -->|top-k passages| G[Prompt with<br/>numbered context]
    G --> H[LLM<br/>Bedrock Claude / Ollama]
    H --> I[Answer with citations<br/>+ source list]
```

## Quick start (free, runs on your laptop)

```bash
git clone https://github.com/Bidarva/paperpilot-rag.git
cd paperpilot-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[local,ui,dev]"
cp .env.example .env          # defaults: HuggingFace embeddings, local index, no LLM
```

Add a few open-access papers (for example from arXiv) to `data/papers/`, then:

```bash
paperpilot ingest data/papers
paperpilot ask "Which models are used for cloud workload forecasting?"
```

With `PAPERPILOT_LLM=none`, PaperPilot returns the most relevant passages. To get written answers for free, install [Ollama](https://ollama.com), run `ollama pull llama3.2`, and set `PAPERPILOT_LLM=ollama`.

## Cloud setup (AWS Bedrock + Pinecone)

1. **AWS:** run `aws configure`, then in the Bedrock console make sure you can use **Titan Text Embeddings v2** and a **Claude** model in your region.
2. **Pinecone:** create a free account and copy your API key.
3. **Install and configure:**

   ```bash
   pip install -e ".[aws,pinecone,ui]"
   ```

   In `.env`:

   ```env
   PAPERPILOT_EMBEDDINGS=bedrock
   PAPERPILOT_VECTOR_STORE=pinecone
   PAPERPILOT_LLM=bedrock
   AWS_REGION=ap-southeast-1
   BEDROCK_CHAT_MODEL_ID=global.anthropic.claude-haiku-5-5
   PINECONE_API_KEY=your-key
   PINECONE_DIMENSION=1024
   ```

4. **Create the index and ingest:**

   ```bash
   paperpilot create-index
   paperpilot ingest data/papers
   ```

> 💡 Bedrock charges per request. Keep the paper set small while testing and set an AWS Budgets alert.

## Usage

**CLI**

```bash
paperpilot ask "How does conformal prediction quantify uncertainty?"
paperpilot ask "What datasets are used?" -k 6 --json
```

**REST API**

```bash
uvicorn paperpilot.api:app --reload
# open http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is split conformal prediction?"}'
```

**Chat UI**

```bash
streamlit run app/streamlit_app.py
```

Upload PDFs from the sidebar, click **Index papers**, and start asking.

**Docker** (cloud setup)

```bash
docker build -t paperpilot .
docker run -p 8000:8000 --env-file .env -v ~/.aws:/root/.aws:ro paperpilot
```

## Project structure

```text
paperpilot-rag/
├── src/paperpilot/
│   ├── config.py       # settings from .env, with validation
│   ├── loaders.py      # PDF/TXT/MD loading, page-level metadata
│   ├── providers.py    # embeddings, vector store and LLM factories
│   ├── rag.py          # ingest, retrieve, answer with citations
│   ├── cli.py          # `paperpilot` command
│   └── api.py          # FastAPI service
├── app/streamlit_app.py
├── tests/              # pytest (fake models, no API keys)
├── data/papers/        # your PDFs (git-ignored)
├── Dockerfile
└── .github/workflows/ci.yml
```

## Testing

```bash
pip install -e ".[dev]" reportlab
pytest -q
```

## Roadmap

- [ ] Evaluation set and metrics (faithfulness, answer relevance) with RAGAS
- [ ] Hybrid search (BM25 + vectors) and re-ranking
- [ ] Metadata filters (by paper, year)
- [ ] Deploy the API on AWS Lambda

## Author

**Bidarva Mondal** — Master of Computing (by Research), Multimedia University, Malaysia
Cloud computing & machine learning · [LinkedIn](https://www.linkedin.com/in/bidarva-mondal)

## License

MIT
