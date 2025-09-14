import os
import io
import pickle
import hashlib
from datetime import datetime
from typing import List, Tuple, Optional

import streamlit as st
import pandas as pd


from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain_community.document_loaders import PyPDFLoader


DEFAULT_LLM = "gpt-4o-mini"              
DEFAULT_EMBED = "text-embedding-3-small" 
VECTORS_DIR = "vectors"                  

os.makedirs(VECTORS_DIR, exist_ok=True)



def file_sha256(file_bytes: bytes) -> str:
    h = hashlib.sha256()
    h.update(file_bytes)
    return h.hexdigest()

def merge_hashes(hashes: List[str]) -> str:
    """Stable hash for a set/list of files."""
    h = hashlib.sha256()
    for x in sorted(hashes):
        h.update(x.encode())
    return h.hexdigest()

def load_pdf_docs(uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile]) -> List[Document]:
    """Load PDFs via PyPDFLoader (saves to temp then loads)."""
    docs: List[Document] = []
    for uf in uploaded_files:
        # Save to a temp path Streamlit provides
        tmp_path = os.path.join(st.session_state["_tmpdir"], f"_pdf_{file_sha256(uf.getvalue())}.pdf")
        with open(tmp_path, "wb") as f:
            f.write(uf.getvalue())
        loader = PyPDFLoader(tmp_path)
        pdf_docs = loader.load()
        # enrich metadata
        for d in pdf_docs:
            d.metadata = {**d.metadata, "source_name": uf.name, "loader": "pdf"}
        docs.extend(pdf_docs)
    return docs

def load_csv_safely_to_df(file_bytes: bytes) -> pd.DataFrame:
    """Try common encodings before falling back to 'replace'."""
    bio = io.BytesIO(file_bytes)
    for enc in ("utf-8", "ISO-8859-1", "cp1252"):
        try:
            bio.seek(0)
            return pd.read_csv(bio, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    bio.seek(0)
    return pd.read_csv(bio, encoding="utf-8", errors="replace", low_memory=False)

def df_to_documents(df: pd.DataFrame, source_name: str, use_cols: Optional[List[str]] = None) -> List[Document]:
    """Convert each DataFrame row into a single Document."""
    if use_cols is None:
        use_cols = list(df.columns)
    docs: List[Document] = []
    for i in range(len(df)):
        row = df.iloc[i]
        # Serialize row as "col: value; col: value; ..."
        parts = [f"{c}: {row[c]}" for c in use_cols]
        content = "; ".join(parts)
        docs.append(Document(
            page_content=content,
            metadata={"row_index": int(i), "source_name": source_name, "columns": use_cols, "loader": "csv"}
        ))
    return docs

def load_csv_docs(uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile],
                  selected_cols: Optional[List[str]] = None) -> List[Document]:
    docs: List[Document] = []
    for uf in uploaded_files:
        df = load_csv_safely_to_df(uf.getvalue())
        use_cols = selected_cols if selected_cols else list(df.columns)
        docs.extend(df_to_documents(df, uf.name, use_cols))
    return docs

def split_documents(docs: List[Document],
                    chunk_size: int = 1000,
                    chunk_overlap: int = 150) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)

def build_or_load_vector(docs: List[Document],
                         embeddings: OpenAIEmbeddings,
                         key: str) -> FAISS:
    """
    Build FAISS from documents with embeddings, or load a cached FAISS index from disk.
    """
    vector_dir = os.path.join(VECTORS_DIR, key)

    if os.path.exists(vector_dir):
        st.info("Loaded existing vector from cache.")
        return FAISS.load_local(vector_dir, embeddings, allow_dangerous_deserialization=True)

    st.info("Building vector store (first time)…")
    vector = FAISS.from_documents(docs, embeddings)
    vector.save_local(vector_dir)
    st.success(f"Vector cached → {vector_dir}")
    return vector


def make_history_aware_retriever(llm: ChatOpenAI, vector: FAISS):
    retriever = vector.as_retriever()
    # Your exact pattern for history-aware retriever prompt
    condense_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        ("user", "Given the above conversation, generate a search query to look up to get information relevant to the conversation")
    ])
    return create_history_aware_retriever(llm, retriever, condense_prompt)

def make_qa_chain(llm: ChatOpenAI):
    # General-purpose, safe RAG prompt (works for any domain)
    qa_prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant. Use the retrieved context to answer the user's question.
If the answer is not in the context, say you don't know concisely.

<context>
{context}
</context>

Question: {input}"""
    )
    return create_stuff_documents_chain(llm, qa_prompt)

def make_rag_chain(llm: ChatOpenAI, vector: FAISS):
    """Create history-aware retriever + stuff combine chain."""
    hist_retriever = make_history_aware_retriever(llm, vector)
    qa_chain = make_qa_chain(llm)
    return create_retrieval_chain(hist_retriever, qa_chain)
from datetime import datetime, timezone
def ensure_tmpdir():
    if "_tmpdir" not in st.session_state:
        # Unique-ish temp dir per session
        
        tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")

        tmpdir = os.path.join(".streamlit_tmp", tag)
        os.makedirs(tmpdir, exist_ok=True)
        st.session_state["_tmpdir"] = tmpdir

def reset_state():
    for k in ["vector", "rag_chain", "docs_key", "all_docs", "chat_history", "last_sources"]:
        if k in st.session_state:
            del st.session_state[k]

#  Streamlit UI 

st.set_page_config(page_title="PDF/CSV RAG — Streamlit + LangChain", page_icon="📚", layout="wide")
st.title("📚 Unified PDF/CSV RAG (LangChain + OpenAI + FAISS)")

ensure_tmpdir()

with st.sidebar:
    st.header("🔐 API & Models")
    # Prefer env var if set; otherwise let user use own 
    default_key = os.environ.get("OPENAI_API_KEY", "")
    api_key = st.text_input("OpenAI API Key", value=default_key, type="password", help="Will use OPENAI_API_KEY env var if present.")
    llm_model = st.text_input("LLM model", value=DEFAULT_LLM, help="Any OpenAI chat model, e.g., gpt-4o, gpt-4o-mini")
    embed_model = st.text_input("Embedding model", value=DEFAULT_EMBED)

    st.divider()
    st.header("⚙️ Chunking")
    chunk_size = st.slider("Chunk size", 300, 3000, 1000, 50)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, 150, 10)

    st.divider()
    if st.button("🧹 Reset session"):
        reset_state()
        st.rerun()

if not api_key:
    st.warning("Please add your OpenAI API key in the sidebar to begin.")
    st.stop()

# Initialize LangChain clients
embeddings = OpenAIEmbeddings(model=embed_model, api_key=api_key)
llm = ChatOpenAI(model=llm_model, temperature=0, api_key=api_key)

st.subheader("1) Upload data")
file_type = st.radio("Choose file type to use (only one type at a time):", ["PDF", "CSV"], horizontal=True)

if file_type == "PDF":
    uploaded = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)
else:
    uploaded = st.file_uploader("Upload one or more CSV files", type=["csv"], accept_multiple_files=True)

csv_col_select: Optional[List[str]] = None
if file_type == "CSV" and uploaded:
    # Peek first file to list columns for optional selection
    first_df = load_csv_safely_to_df(uploaded[0].getvalue())
    with st.expander("Select CSV columns to index (optional)"):
        csv_col_select = st.multiselect("Columns", list(first_df.columns))

build_clicked = st.button("🔧 Build (or load) vector store", type="primary", use_container_width=True, disabled=not uploaded)

if build_clicked and uploaded:
    # Hash all uploaded files to create a unique cache key
    file_hashes = [file_sha256(uf.getvalue()) for uf in uploaded]
    docs_key = f"{file_type.lower()}_{merge_hashes(file_hashes)}_{chunk_size}_{chunk_overlap}_{embed_model}"
    st.write("Cache key:", docs_key)

    # Load documents
    if file_type == "PDF":
        docs = load_pdf_docs(uploaded)
    else:
        docs = load_csv_docs(uploaded, selected_cols=csv_col_select)

    st.write(f"Loaded {len(docs)} base docs.")
    # Split
    split_docs = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    st.write(f"Split into {len(split_docs)} chunks.")

    # Build or load vector; persist to pickle (your requested pattern)
    vector = build_or_load_vector(split_docs, embeddings, docs_key)

    # Create the RAG chain with history-aware retriever
    rag_chain = make_rag_chain(llm, vector)

    # Save in session
    st.session_state["vector"] = vector
    st.session_state["rag_chain"] = rag_chain
    st.session_state["docs_key"] = docs_key
    st.session_state["all_docs"] = split_docs
    st.session_state.setdefault("chat_history", [])
    st.success("Ready! Ask questions below 👇")

st.divider()
st.subheader("2) Ask questions")

if "rag_chain" not in st.session_state:
    st.info("Upload files and click **Build (or load) vector store** to start.")
    st.stop()

# Chat UI
for m in st.session_state["chat_history"]:
    if isinstance(m, HumanMessage):
        with st.chat_message("user"):
            st.write(m.content)
    else:
        with st.chat_message("assistant"):
            st.write(m.content)

user_q = st.chat_input("Type your question about the uploaded data…")

if user_q:
    st.session_state["chat_history"].append(HumanMessage(user_q))
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = st.session_state["rag_chain"].invoke({
                "input": user_q,
                "chat_history": st.session_state["chat_history"],
            })
            answer = result.get("answer", "").strip()
            st.write(answer if answer else "_(No answer returned.)_")

            # Show sources
            ctx_docs: List[Document] = result.get("context", []) or []
            if ctx_docs:
                with st.expander("Show retrieved sources"):
                    for i, d in enumerate(ctx_docs, 1):
                        meta = d.metadata or {}
                        src = meta.get("source", meta.get("source_name", ""))
                        loader = meta.get("loader", "")
                        preview = (d.page_content[:500] + "…") if len(d.page_content) > 500 else d.page_content
                        st.markdown(f"**[{i}]** `{loader}` — *{src}*")
                        st.code(preview)

            st.session_state["chat_history"].append(AIMessage(answer))