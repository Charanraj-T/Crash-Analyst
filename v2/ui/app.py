import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from langchain_core.output_parsers import StrOutputParser

from agent import PoemAgent
from core import LLMFactory, PromptTemplates
from rag import RAGRetriever, VectorStoreManager, DocumentProcessor
from utils import log_config


class PoemGeneratorUI:

    def __init__(self):
        self.logger = log_config()
        self.llm = LLMFactory().get_llm()
        self.vectorstore = VectorStoreManager().get_vectorstore()
        self.doc_processor = DocumentProcessor()
        self.rag_retriever = RAGRetriever()

    def _generate_poem_simple(self, topic: str) -> str:
        prompt = PromptTemplates.poem_generator()
        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({"topic": topic})

    def _generate_poem_rag(self, topic: str) -> str:
        context = self.rag_retriever.retrieve_formatted(topic)
        prompt = PromptTemplates.poem_generator_with_rag()
        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({"topic": topic, "context": context})

    def run(self):
        st.set_page_config(page_title="Poem Generator", layout="wide")
        st.sidebar.title("⚙️ Menu")

        section = st.sidebar.radio(
            "Select Section",
            ("🎭 Poem Generator", "📚 Knowledge Base")
        )

        if section == "🎭 Poem Generator":
            self._render_poem_generator()
        else:
            self._render_knowledge_base()

    def _render_poem_generator(self):
        st.title("🎭 Poem Generator")

        with st.form("poem_form"):
            topic = st.text_input("Enter a topic:", placeholder="e.g., nature, love, adventure")
            use_rag = st.checkbox("📖 Enable Knowledge Base")
            use_agent = st.checkbox("🤖 Enable Agent")

            submitted = st.form_submit_button("Generate Poem", use_container_width=True)

            if submitted and topic:
                with st.spinner("Generating..."):
                    try:
                        if use_agent:
                            if use_rag:
                                agent = PoemAgent(use_rag=True)
                                result = agent.generate(topic, self._generate_poem_rag)
                            else:
                                agent = PoemAgent(use_rag=False)
                                result = agent.generate(topic, self._generate_poem_simple)
                        elif use_rag:
                            result = self._generate_poem_rag(topic)
                        else:
                            result = self._generate_poem_simple(topic)

                        st.success("✅ Poem generated!")
                        st.text_area("Generated Poem", result, height=300, disabled=True)
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")

    def _render_knowledge_base(self):
        st.title("📚 Knowledge Base Management")

        tab1, tab2 = st.tabs(["Upload", "Manage"])

        with tab1:
            uploaded_file = st.file_uploader(
                "Upload a document",
                type=["pdf", "txt"],
                help="Upload PDF or TXT files"
            )

            if uploaded_file and st.button("Store in Knowledge Base"):
                with st.spinner("Processing..."):
                    try:
                        docs = self.doc_processor.process_uploaded_file(uploaded_file)
                        self.vectorstore.add_documents(docs)
                        st.success(f"✅ {uploaded_file.name} stored successfully!")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")

        with tab2:
            if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
                try:
                    self.vectorstore.delete_collection()
                    st.success("✅ Knowledge Base cleared!")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")


if __name__ == "__main__":
    app = PoemGeneratorUI()
    app.run()
