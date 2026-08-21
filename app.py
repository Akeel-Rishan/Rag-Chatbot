import os
import time
import tempfile
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

# LangChain components
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from possible parent locations
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
load_dotenv(dotenv_path=BASE_DIR / ".env")
load_dotenv(dotenv_path=ROOT_DIR / ".env")

# Page Configuration
st.set_page_config(
    page_title="AI Document Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished, modern UI
st.markdown("""
<style>
    /* Metric cards styling */
    .metric-box {
        background-color: #1e2130;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #38bdf8;
        margin-top: 4px;
    }
    
    /* Chunk card styling */
    .chunk-card {
        background-color: #1a1e29;
        border-left: 4px solid #38bdf8;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 12px;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    .chunk-meta {
        font-weight: 600;
        color: #60a5fa;
        font-size: 0.85rem;
        margin-bottom: 6px;
    }

    /* Quick question pill buttons */
    .stButton>button {
        border-radius: 8px;
        transition: all 0.2s ease;
    }
</style>
""", unsafe_allow_html=True)


# --- Cached Resources ---
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    """Load sentence transformer embedding model once and cache in memory."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vector_store(pdf_path: str, chunk_size: int, chunk_overlap: int, _embeddings):
    """Loads PDF pages, splits into chunks, and creates an in-memory Chroma vector store."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(pages)
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings
    )
    return vector_store, pages, chunks


# --- System Prompt Definition ---
SYSTEM_PROMPT = """\
You are a helpful and knowledgeable document assistant.

Answer the question accurately using ONLY the context provided below.

If the context does not contain enough information to answer the question,
say clearly: "I cannot find sufficient information in the provided document to answer that question."
Do not make up facts or extrapolate beyond what is stated in the context.

Context:
{context}
"""


# --- Helper to format retrieved documents ---
def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# --- Build RAG Chain ---
def create_rag_chain(vector_store, model_name: str, temperature: float, k: int, api_key: str):
    """Constructs LCEL RAG chain using the configured LLM and retriever."""
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=api_key
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


# --- Application Header ---
st.title("Interactive AI Knowledge Assistant")
st.caption("Powered by LangChain LCEL • ChromaDB Vector Store • Google Gemini • Sentence Transformers")

# --- Sidebar: Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # 1. API Key handling
    default_key = os.getenv("GOOGLE_API_KEY", "")
    api_key_input = st.text_input(
        "Google API Key",
        value=default_key,
        type="password",
        help="Reads from .env by default. Enter your Gemini API key here."
    )
    
    if not api_key_input:
        st.warning("⚠️ Please provide a valid Google Gemini API Key.")
    
    st.divider()
    
    # 2. Document Selection
    st.subheader("📄 Knowledge Base Document")
    doc_choice = st.radio(
        "Select Document Source:",
        ["Default: Telecom Reference Guide", "Upload Custom PDF"],
        index=0
    )
    
    active_pdf_path = None
    doc_display_name = ""
    
    default_telecom_pdf = BASE_DIR / "telecom_guide.pdf"
    
    if doc_choice == "Default: Telecom Reference Guide":
        if default_telecom_pdf.exists():
            active_pdf_path = str(default_telecom_pdf)
            doc_display_name = "telecom_guide.pdf"
            st.success(f"Loaded: `{doc_display_name}`")
        else:
            st.error(f"Default PDF not found at `{default_telecom_pdf}`")
    else:
        uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
        if uploaded_file is not None:
            # Save uploaded file to a temporary file
            temp_dir = tempfile.gettempdir()
            temp_path = os.path.join(temp_dir, f"uploaded_{uploaded_file.name}")
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            active_pdf_path = temp_path
            doc_display_name = uploaded_file.name
            st.success(f"Loaded: `{uploaded_file.name}`")
    
    st.divider()
    
    # 3. Model & Hyperparameters
    st.subheader("🤖 Model & RAG Tuning")
    selected_model = st.selectbox(
        "LLM Model",
        ["gemini-3.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite", "gemini-3.6-flash"],
        index=0
    )
    
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.05,
                            help="0.0 makes answers strictly factual; higher values increase creativity.")
    
    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=1, max_value=8, value=3, step=1,
                      help="Number of most relevant chunks to feed to the LLM.")
    
    with st.expander("✂️ Chunking Settings (Advanced)"):
        chunk_size = st.number_input("Chunk Size (characters)", min_value=200, max_value=2000, value=600, step=50)
        chunk_overlap = st.number_input("Chunk Overlap (characters)", min_value=0, max_value=500, value=100, step=25)
    
    st.divider()
    reindex_btn = st.button("🔄 Reload / Re-index Document", use_container_width=True)


# --- Load Embeddings & Build Vector Store ---
if "vector_store" not in st.session_state or reindex_btn or st.session_state.get("current_doc") != active_pdf_path:
    if active_pdf_path and os.path.exists(active_pdf_path):
        with st.spinner("⏳ Embedding document and building vector store in Chroma..."):
            try:
                embeddings = load_embedding_model()
                vs, pages, chunks = build_vector_store(
                    pdf_path=active_pdf_path,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    _embeddings=embeddings
                )
                st.session_state["vector_store"] = vs
                st.session_state["pages"] = pages
                st.session_state["chunks"] = chunks
                st.session_state["current_doc"] = active_pdf_path
                st.session_state["doc_name"] = doc_display_name
                st.toast(f"✅ Indexed {len(chunks)} chunks from {len(pages)} pages!", icon="🚀")
            except Exception as e:
                st.error(f"Error processing document: {e}")
                st.stop()
    else:
        st.info("👋 Please select or upload a valid PDF document to begin.")
        st.stop()


# --- Display Key Metrics Row ---
if "chunks" in st.session_state:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Document</div>
            <div class="metric-value" style="font-size:1.05rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="{st.session_state.get('doc_name', '')}">
                📄 {st.session_state.get('doc_name', 'None')}
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Total Pages</div>
            <div class="metric-value">📑 {len(st.session_state.get('pages', []))} Pages</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Vector Chunks</div>
            <div class="metric-value">🧩 {len(st.session_state.get('chunks', []))} Chunks</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Embedding Model</div>
            <div class="metric-value" style="font-size:1.05rem;">⚡ all-MiniLM-L6</div>
        </div>
        """, unsafe_allow_html=True)


# --- Tabs for Main Interface ---
tab_chat, tab_vector_search, tab_chunks, tab_architecture = st.tabs([
    "💬 Document Q&A Chat",
    "🔍 Vector Search Playground",
    "📑 Chunk Explorer",
    "🧠 RAG Architecture & Flow"
])


# ==========================================
# TAB 1: Chat & Q&A Interface
# ==========================================
with tab_chat:
    # Initialize message history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Quick Sample Questions for Telecom Guide
    if st.session_state.get("doc_name") == "telecom_guide.pdf":
        st.markdown("**💡 Try these example questions:**")
        col_q1, col_q2 = st.columns(2)
        with col_q1:
            if st.button("📡 What is VoLTE and how does it improve call quality?", use_container_width=True):
                st.session_state["user_prompt"] = "What is VoLTE and how does it improve call quality?"
            if st.button("✈️ How does international roaming work and what charges to expect?", use_container_width=True):
                st.session_state["user_prompt"] = "How does international roaming work and what charges should I expect?"
        with col_q2:
            if st.button("🛠️ What are the troubleshooting steps for connectivity issues?", use_container_width=True):
                st.session_state["user_prompt"] = "What are the troubleshooting steps for connectivity issues?"
            if st.button("📶 What are the key differences between 4G and 5G networks?", use_container_width=True):
                st.session_state["user_prompt"] = "What are the main differences between 4G LTE and 5G networks?"
    
    st.divider()
    
    # Render Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander(f"🔍 View {len(msg['sources'])} Retrieved Context Chunks (Top-K Sources)"):
                    for idx, doc in enumerate(msg["sources"], start=1):
                        page_num = doc.metadata.get("page", 0) + 1 if isinstance(doc.metadata.get("page"), int) else doc.metadata.get("page_label", "N/A")
                        st.markdown(f"""
                        <div class="chunk-card">
                            <div class="chunk-meta">📌 Chunk #{idx} — Page {page_num}</div>
                            <div>{doc.page_content}</div>
                        </div>
                        """, unsafe_allow_html=True)
    
    # Clear conversation button
    if st.session_state.messages:
        if st.button("🗑️ Clear Chat History", type="secondary"):
            st.session_state.messages = []
            st.rerun()
    
    # Chat Input Handling
    query_input = st.chat_input("Ask any question about the document...")
    
    # Check if a prompt was triggered via sample buttons
    if "user_prompt" in st.session_state:
        query_input = st.session_state.pop("user_prompt")
    
    if query_input:
        if not api_key_input:
            st.error("Please enter a valid Google Gemini API Key in the sidebar.")
        else:
            # 1. Add user message
            st.session_state.messages.append({"role": "user", "content": query_input})
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(query_input)
            
            # 2. Generate response via RAG Chain
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("🔍 Retrieving chunks & generating answer..."):
                    start_time = time.time()
                    try:
                        chain, retriever = create_rag_chain(
                            vector_store=st.session_state["vector_store"],
                            model_name=selected_model,
                            temperature=temperature,
                            k=top_k,
                            api_key=api_key_input
                        )
                        
                        # Retrieve documents explicitly for UI inspection
                        retrieved_docs = retriever.invoke(query_input)
                        
                        # Invoke RAG chain
                        response_text = chain.invoke(query_input)
                        elapsed_time = round(time.time() - start_time, 2)
                        
                        st.markdown(response_text)
                        st.caption(f"⚡ Responded in {elapsed_time}s using {selected_model} (Top-{top_k} Chunks)")
                        
                        # Display Source Citations
                        if retrieved_docs:
                            with st.expander(f"🔍 View {len(retrieved_docs)} Retrieved Context Chunks (Top-K Sources)"):
                                for idx, doc in enumerate(retrieved_docs, start=1):
                                    page_num = doc.metadata.get("page", 0) + 1 if isinstance(doc.metadata.get("page"), int) else doc.metadata.get("page_label", "N/A")
                                    st.markdown(f"""
                                    <div class="chunk-card">
                                        <div class="chunk-meta">📌 Chunk #{idx} — Page {page_num}</div>
                                        <div>{doc.page_content}</div>
                                    </div>
                                    """, unsafe_allow_html=True)
                        
                        # Save in session history
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response_text,
                            "sources": retrieved_docs
                        })
                    except Exception as err:
                        st.error(f"Error during RAG execution: {err}")


# ==========================================
# TAB 2: Vector Search Playground (Step 4 Demo)
# ==========================================
with tab_vector_search:
    st.subheader("🔍 Semantic Similarity Search (Retriever Inspection)")
    st.write("Test the vector retriever independently without calling the LLM. See which chunks have the highest similarity match for any query.")
    
    vs_query = st.text_input("Enter search query to test similarity:", value="VoLTE voice quality and settings")
    vs_k = st.slider("Number of Nearest Chunks to Retrieve", min_value=1, max_value=10, value=4)
    
    if st.button("🚀 Run Vector Search", type="primary"):
        if "vector_store" in st.session_state:
            with st.spinner("Searching Chroma vector database..."):
                retriever = st.session_state["vector_store"].as_retriever(search_kwargs={"k": vs_k})
                results = retriever.invoke(vs_query)
                
                st.success(f"Retrieved {len(results)} matching chunks for query: **\"{vs_query}\"**")
                
                for idx, doc in enumerate(results, start=1):
                    page_num = doc.metadata.get("page", 0) + 1 if isinstance(doc.metadata.get("page"), int) else doc.metadata.get("page_label", "N/A")
                    with st.expander(f"Match #{idx} — Page {page_num} ({len(doc.page_content)} characters)", expanded=True):
                        st.markdown(f"**Document Page:** `{page_num}` | **Source:** `{doc.metadata.get('source', 'Uploaded File')}`")
                        st.info(doc.page_content)


# ==========================================
# TAB 3: Chunk Explorer
# ==========================================
with tab_chunks:
    st.subheader("📑 Document Chunk Explorer")
    st.write(f"Inspect all **{len(st.session_state.get('chunks', []))} chunks** produced by `RecursiveCharacterTextSplitter`.")
    
    search_chunk = st.text_input("Filter chunks by keyword:", placeholder="Type a keyword e.g. 'SIM', 'roaming', '5G'...")
    
    chunks_list = st.session_state.get("chunks", [])
    if search_chunk:
        filtered_chunks = [c for c in chunks_list if search_chunk.lower() in c.page_content.lower()]
    else:
        filtered_chunks = chunks_list
        
    st.caption(f"Displaying {len(filtered_chunks)} of {len(chunks_list)} total chunks:")
    
    for i, c in enumerate(filtered_chunks[:50], start=1):
        page_val = c.metadata.get("page", 0) + 1 if isinstance(c.metadata.get("page"), int) else c.metadata.get("page_label", "N/A")
        with st.expander(f"Chunk #{i} — Page {page_val} ({len(c.page_content)} chars)"):
            st.markdown(f"**Metadata:** `{c.metadata}`")
            st.text(c.page_content)


# ==========================================
# TAB 4: RAG Architecture & Flow
# ==========================================
with tab_architecture:
    st.subheader("🧠 How Retrieval-Augmented Generation (RAG) Works")
    
    st.markdown("""
    RAG combines **Retrieval** (finding relevant passages in custom documents) with **Generation** (LLM generating answers conditioned on those passages) to provide grounded, hallucination-free answers.
    """)
    
    st.markdown("""
    ```
    ┌─────────────────────────┐
    │ 1. Load Document (PDF)  │  PyPDFLoader extracts pages
    └───────────┬─────────────┘
                │
                ▼
    ┌─────────────────────────┐
    │ 2. Split into Chunks    │  RecursiveCharacterTextSplitter (chunk_size=600, overlap=100)
    └───────────┬─────────────┘
                │
                ▼
    ┌─────────────────────────┐
    │ 3. Embeddings & Storage │  sentence-transformers/all-MiniLM-L6-v2 (384-dim vectors)
    │    Chroma Vector DB     │
    └───────────┬─────────────┘
                │
    ┌───────────┴─────────────┐
    │ 4. User Question Input  │  Embed question & perform similarity search in Chroma (top-k)
    └───────────┬─────────────┘
                │
                ▼
    ┌─────────────────────────┐
    │ 5. Augmented Prompt     │  System prompt + Context chunks + User question
    └───────────┬─────────────┘
                │
                ▼
    ┌─────────────────────────┐
    │ 6. Google Gemini LLM    │  Generates strictly factual response citing provided context
    └─────────────────────────┘
    ```
    """)
    
    st.markdown("""
    ### Why this pipeline prevents hallucination:
    1. **Strict System Prompt:** Instructs the LLM to only answer if the fact exists in the retrieved context chunks.
    2. **Semantic Similarity:** Chroma finds the top $k$ mathematically closest text chunks to the question.
    3. **Transparency:** Every generated response shows the exact passages and PDF pages used to answer.
    """)
