import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import streamlit as st

from agent import AccidentAnalysisAgent
from rag import dataframe_store, vectorstore
from rag.document_processor import DocumentProcessor
from utils import log_config

MAX_ROWS = 20_000


class AccidentAnalysisUI:

    def __init__(self):
        self.logger = log_config()
        if "messages" not in st.session_state:
            st.session_state.messages = []
        if "use_rag" not in st.session_state:
            st.session_state.use_rag = True
        if "data_records" not in st.session_state:
            try:
                st.session_state.data_records = vectorstore.count()
            except Exception:
                st.session_state.data_records = 0

    def _upload_data_section(self):
        st.subheader("Upload accident data")
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="Each row is embedded as one record for retrieval-augmented answers.",
        )

        if not uploaded_file:
            return

        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            return

        st.success(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
        with st.expander("Preview data"):
            st.dataframe(df.head(20), use_container_width=True)

        if len(df) > MAX_ROWS:
            st.warning(
                f"This file has {len(df):,} rows; only the first {MAX_ROWS:,} will be "
                "ingested to keep embedding time reasonable."
            )
            df = df.head(MAX_ROWS)

        if st.button("Ingest into vector store", type="primary", use_container_width=True):
            with st.spinner(f"Embedding {len(df):,} records..."):
                try:
                    documents = DocumentProcessor.process_dataframe(df, source=uploaded_file.name)
                    vectorstore.add_documents(documents)
                    dataframe_store.save(df)
                    st.session_state.data_records = vectorstore.count()
                    st.success(f"Ingested {len(documents):,} records. Total stored: {st.session_state.data_records:,}")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    def _manage_data_section(self):
        st.divider()
        st.subheader("Manage stored data")
        st.caption(f"{st.session_state.data_records:,} records currently stored.")
        if st.session_state.data_records and st.button("Clear stored data", use_container_width=True):
            vectorstore.delete_collection()
            dataframe_store.clear()
            st.session_state.data_records = 0
            st.rerun()

    def _chat_section(self):
        if st.session_state.data_records:
            st.caption(f"RAG context: {st.session_state.data_records:,} records loaded")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        if query := st.chat_input("Ask a question about road accidents..."):
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.write(query)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing..."):
                    try:
                        use_rag = st.session_state.use_rag and st.session_state.data_records > 0
                        agent = AccidentAnalysisAgent(use_rag=use_rag)
                        result = agent.analyze(query)
                        st.write(result)
                        st.session_state.messages.append({"role": "assistant", "content": result})
                    except Exception as e:
                        error_msg = f"Error: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})

    def run(self):
        st.set_page_config(page_title="Road Safety Analysis", page_icon="🚨", layout="wide")

        with st.sidebar:
            page = st.radio("Navigate", ["Chat", "Data"], label_visibility="collapsed")

            st.divider()
            st.header("Settings")

            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

            st.toggle(
                "Use RAG",
                key="use_rag",
                help="Ground answers in the uploaded data instead of the model's own knowledge.",
                disabled=st.session_state.data_records == 0,
            )
            if st.session_state.data_records == 0:
                st.caption("Upload data in the Data tab to enable RAG.")

            st.divider()
            st.caption("Powered by LangChain + Groq")

        st.title("Road Safety Analysis")

        if page == "Chat":
            self._chat_section()
        else:
            self._upload_data_section()
            self._manage_data_section()


if __name__ == "__main__":
    AccidentAnalysisUI().run()
