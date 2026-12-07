# API image for the cloud setup (Bedrock + Pinecone).
# For local HuggingFace embeddings, add the [local] extra (it pulls in PyTorch, so the image gets much bigger).
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN pip install --no-cache-dir ".[aws,pinecone]"

ENV PAPERPILOT_EMBEDDINGS=bedrock \
    PAPERPILOT_VECTOR_STORE=pinecone \
    PAPERPILOT_LLM=bedrock

EXPOSE 8000
CMD ["uvicorn", "paperpilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
