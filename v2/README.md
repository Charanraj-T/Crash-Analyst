# Accident Data Analysis Agent

A Streamlit chat app that answers natural-language questions about road accident data, grounded in your own uploaded CSV via retrieval-augmented generation (RAG).

## Features

- Chat interface backed by a tool-calling agent (Groq LLM)
- Upload a CSV of accident records; each row is embedded and stored in a persistent Chroma vector store
- Two tools, chosen automatically per question:
  - **RAG_Retriever** — semantic search over individual rows, for lookups ("show me examples of...")
  - **Accident_Data_Aggregator** — runs real pandas computations over the full dataset, for counts/rankings/summaries ("how many...", "top N...")
- Toggle RAG on/off, clear chat, clear stored data

## Project Structure

```
v2/
├── config/          # Settings (Pydantic)
├── core/            # LLM and embeddings factories
├── rag/             # Vector store, retriever, dataframe store, CSV document processing
├── agent/           # Tool-calling agent + tools (RAG retriever, pandas aggregator)
├── ui/              # Streamlit app
├── utils/           # Logging helper
├── data/            # Sample dataset
├── test_flows.py    # Smoke tests for the main flows
└── requirements.txt
```

## Quick Start

```bash
cd v2
python -m venv venv
source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env          # then set GROQ_API_KEY
streamlit run ui/app.py
```

The app opens at `http://localhost:8501`. Upload a CSV in the **Data** tab, ingest it, then ask questions in the **Chat** tab.

## Configuration

`.env`:

```
GROQ_API_KEY=your_groq_api_key_here
```

Optional settings (see `config/settings.py` for defaults): `MAX_ITERATIONS`, `CHROMA_PERSIST_DIR`, `EMBEDDING_MODEL`, `LOG_LEVEL`.

## Dataset

A sample dataset lives at `data/indian_roads_dataset.csv`
([source](https://www.kaggle.com/datasets/sehaj1104/indian-road-accident-dataset-20222025/data)). Upload any CSV with a similar row-per-accident shape through the Data tab.

## Tech Stack

| Component | Purpose |
| --- | --- |
| Streamlit | Web UI |
| LangChain + langchain-groq | Agent orchestration, LLM calls |
| Groq | LLM inference |
| Chroma | Vector store |
| HuggingFace sentence-transformers | Embeddings (`all-MiniLM-L6-v2`) |

Exact pinned versions are in `requirements.txt`.

## Notes

- First run downloads the embedding model (~100MB).
- The vector store persists under `CHROMA_PERSIST_DIR` (default `./chroma_db`) across restarts.
- Run `python test_flows.py` to smoke-test config, LLM, embeddings, vector store, and agent wiring.
