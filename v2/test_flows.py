#!/usr/bin/env python3
"""Smoke tests exercising the main app flows end to end."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from agent import AccidentAnalysisAgent
from config import get_settings
from core import get_embeddings, get_llm
from rag import DocumentProcessor, RAGRetriever, vectorstore
from utils import log_config

SAMPLE_DF = pd.DataFrame({
    "accident_id": [1, 2],
    "city": ["Delhi", "Mumbai"],
    "state": ["Delhi", "Maharashtra"],
    "severity": ["high", "medium"],
})


def test_configuration():
    settings = get_settings()
    assert settings.groq_api_key
    print(f"Config OK — chroma_dir={settings.chroma_persist_dir}, embedding_model={settings.embedding_model}")


def test_llm_initialization():
    llm = get_llm()
    print(f"LLM OK — {llm.__class__.__name__}")


def test_embeddings_initialization():
    embeddings = get_embeddings()
    vector = embeddings.embed_query("accident in bangalore")
    print(f"Embeddings OK — dimension={len(vector)}")


def test_vectorstore_initialization():
    store = vectorstore.get_vectorstore()
    print(f"Vector store OK — {store.__class__.__name__}, records={vectorstore.count()}")


def test_document_processing():
    docs = DocumentProcessor.process_dataframe(SAMPLE_DF)
    assert len(docs) == len(SAMPLE_DF)
    print(f"Document processing OK — sample: {docs[0].page_content[:60]}...")


def test_rag_retriever():
    RAGRetriever()
    print("RAG retriever OK")


def test_agent_without_rag():
    AccidentAnalysisAgent(use_rag=False)
    print("Agent (no RAG) OK")


def test_agent_with_rag():
    AccidentAnalysisAgent(use_rag=True)
    print("Agent (with RAG) OK")


def test_simple_query():
    llm = get_llm()
    response = llm.invoke("What are the common causes of road accidents in India? Answer in one sentence.")
    print(f"Simple query OK — {response.content[:150]}...")


TESTS = [
    ("Configuration", test_configuration),
    ("LLM init", test_llm_initialization),
    ("Embeddings init", test_embeddings_initialization),
    ("Vector store init", test_vectorstore_initialization),
    ("Document processing", test_document_processing),
    ("RAG retriever", test_rag_retriever),
    ("Agent (no RAG)", test_agent_without_rag),
    ("Agent (with RAG)", test_agent_with_rag),
    ("Simple query", test_simple_query),
]


def run_all_tests() -> bool:
    log_config()
    results = []
    for name, test_func in TESTS:
        print(f"\n--- {name} ---")
        try:
            test_func()
            results.append((name, True))
        except Exception as e:
            print(f"FAILED: {e}")
            results.append((name, False))

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} tests passed")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return passed == len(results)


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
