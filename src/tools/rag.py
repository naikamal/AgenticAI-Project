# Placeholder RAG tool

import os, glob
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DB_DIR = os.getenv("CHROMA_DIR", "data/chroma")

def _discover_docs(data_dir: str):
    paths = []
    for p in glob.glob(os.path.join(data_dir, "**", "*"), recursive=True):
        if p.lower().endswith((".pdf", ".docx", ".txt")):
            paths.append(p)
    return paths

def build_index(data_dir: str = "data"):
    paths = _discover_docs(data_dir)
    if not paths:
        print("No documents found in", data_dir)
        return None
    docs = []
    for path in paths:
        if path.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())
        elif path.lower().endswith(".docx"):
            docs.extend(Docx2txtLoader(path).load())
        elif path.lower().endswith(".txt"):
            docs.extend(TextLoader(path, encoding="utf-8").load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    splits = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectordb = Chroma.from_documents(splits, embeddings, persist_directory=DB_DIR)
    vectordb.persist()
    print(f"Indexed {len(splits)} chunks into {DB_DIR}")
    return vectordb

def load_index():
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    if not os.path.isdir(DB_DIR):
        return None
    return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

class RAGQuery(BaseModel):
    question: str = Field(..., description="A question to answer using local documents.")

def _ask_docs(question: str) -> str:
    db = load_index()
    if db is None:
        return "No document index found. Run: python -m src.tools.rag --build --data_dir data"
    retriever = db.as_retriever(search_kwargs={"k": 4})
    docs = retriever.get_relevant_documents(question)
    if not docs:
        return "No relevant passages found."
    context = "\n\n".join([f"[{i+1}] {d.metadata.get('source','')}\n{d.page_content}" for i, d in enumerate(docs)])
    return f"Context to use when answering:\n{context}"

def get_rag_tool() -> StructuredTool:
    return StructuredTool.from_function(
        name="ask_docs",
        description=(
            "Retrieve and return the most relevant passages from your local document index. "
            "Call this when the user asks about the uploaded/local documents."
        ),
        func=_ask_docs,
        args_schema=RAGQuery,
    )

if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()
    os.makedirs("data", exist_ok=True)
    os.makedirs(DB_DIR, exist_ok=True)
    if args.build:
        build_index(args.data_dir)

