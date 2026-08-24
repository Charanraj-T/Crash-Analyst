# Agentic RAG - Poem Generator v2

Modern implementation of a Poem Generator with Retrieval-Augmented Generation (RAG) and Agent capabilities.

## Features

- 🎭 **Poem Generation**: Create poems on any topic
- 📚 **RAG Support**: Enhance poems with knowledge base context
- 🤖 **Agent Mode**: Intelligent agent-based poem generation
- 🎯 **Clean Architecture**: Modular, maintainable codebase
- ⚡ **Latest Stack**: Updated dependencies with best practices

## Project Structure

```
v2/
├── config/          # Configuration management
├── core/            # LLM, embeddings, prompts
├── rag/             # Vector store, retrieval, document processing
├── agent/           # Agent and tools
├── ui/              # Streamlit interface
├── utils/           # Helper functions
├── main.py          # Entry point (FastAPI/CLI)
├── run_app.py       # Streamlit wrapper
└── requirements.txt
```

## Quick Start

### macOS/Linux

```bash
cd v2
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Update .env with your GROQ_API_KEY
streamlit run ui/app.py
```

### Windows

```bash
cd v2
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
REM Update .env with your GROQ_API_KEY
streamlit run ui/app.py
```

## Configuration

Update `.env` with your API key:

```
GROQ_API_KEY=your_groq_api_key_here
LOG_LEVEL=INFO
CHROMA_PERSIST_DIR=./chroma_db
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

## Usage

```bash
streamlit run ui/app.py
```

The app will open at `http://localhost:8501`

### Features

- **Poem Generator**: Generate poems with different styles
- **Knowledge Base**: Upload PDFs/TXT files for RAG
- **Agent Mode**: Intelligent poem generation with tool use
