# Accident Data Analysis Agent — v3

Same app as v2 (Streamlit chat over an uploaded accident CSV, RAG + dataset aggregation), rebuilt on current-generation packages with less code.

## What changed from v2

| | v2 | v3 |
| --- | --- | --- |
| Agent runtime | `create_tool_calling_agent` + `AgentExecutor` (LangChain 0.3) | `create_agent` (LangChain 1.3, LangGraph-based) — one call, no executor |
| Aggregator tool | Nested `langchain-experimental` pandas agent (own ReAct loop) | One `@tool` function: LLM writes a single pandas expression, we `eval()` it directly |
| LLM calls per aggregate question | ~4 (two nested agents each deciding + synthesizing) | ~2 (one decide, one synthesize) |
| `langchain-experimental` dependency | Yes — **officially sunset/unmaintained** | Removed entirely |
| Total app code | 504 lines / 19 files | 435 lines / 17 files |
| RAG tool | `RAGRetriever` class (init + 3 methods) | One `@tool`-decorated function |
| `use_rag` flag / toggle | Manual, threaded through UI → agent | Gone — agent checks `vectorstore.count()` itself |

Functionally verified equivalent: same CSV ingestion flow, same RAG lookup behavior, same aggregate-question behavior (counts, top-N, groupby), same Streamlit UI (Chat / Data nav).

## Quick start

```bash
cd v3
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set GROQ_API_KEY
streamlit run ui/app.py
```

Run `python test_flows.py` to smoke-test config, LLM, embeddings, vector store, and agent wiring.

## Dataset

No sample dataset is bundled. If you want one to try the app with:

1. Download the Indian Road Accident Dataset from [Kaggle](https://www.kaggle.com/datasets/sehaj1104/indian-road-accident-dataset-20222025/data).
2. Place the CSV in `data/` (create the folder if it doesn't exist).
3. Upload it through the **Data** tab in the running app to ingest it.

Any CSV with a similar row-per-accident shape works — the dataset isn't hardcoded anywhere.

## Notes

- The aggregator tool evaluates one pandas expression per call (via a restricted `eval`, not arbitrary multi-statement code execution) — narrower than v2's REPL-based approach, still covers counts/totals/top-N/groupby, which is what real usage exercised.
- `GROQ_MODEL` in `.env` controls the model (default `qwen/qwen3.6-27b`).
