from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from config import get_settings


class DocumentProcessor:

    def __init__(self):
        settings = get_settings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )

    def process_pdf(self, file_path: str) -> list:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return self.text_splitter.split_documents(documents)

    def process_text(self, text: str) -> list:
        doc = Document(page_content=text)
        return self.text_splitter.split_documents([doc])

    def process_uploaded_file(self, uploaded_file) -> list:
        if uploaded_file.type == "application/pdf":
            with open("/tmp/temp.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())
            return self.process_pdf("/tmp/temp.pdf")
        elif uploaded_file.type == "text/plain":
            text = uploaded_file.read().decode("utf-8")
            return self.process_text(text)
        else:
            raise ValueError(f"Unsupported file type: {uploaded_file.type}")
