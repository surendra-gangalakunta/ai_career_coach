from __future__ import annotations

import streamlit as st

from src.file_utils import read_uploaded_file
from src.rag_engine import (
    create_documents,
    split_documents,
    build_vectorstore,
    run_career_coach,
    generate_complete_report,
)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Career Coach | Traditional RAG",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom Soft-Light Professional CSS
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Soft tinted slate-blue canvas (no harsh pure white) */
    .stApp {
        background-color: #eef2f6;
        color: #1e293b;
    }

    /* Force dark, crisp headings & labels regardless of Streamlit theme */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4 {
        color: #0f172a !important;
    }

    .stApp p, .stApp li, .stApp label,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #334155 !important;
    }

    /* Sidebar soft cool tint */
    section[data-testid="stSidebar"] {
        background-color: #e2e8f0;
        border-right: 1px solid #cbd5e1;
    }

    /* Main container spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Tabs readability fix */
    button[data-baseweb="tab"] p {
        color: #475569 !important;
        font-weight: 600;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #1d4ed8 !important;
    }

    /* Hero Banner - Soft Blue-Indigo Gradient */
    .hero-card {
        background: linear-gradient(135deg, #dbeafe 0%, #e0e7ff 55%, #e0f2fe 100%);
        padding: 2.3rem 2.6rem;
        border-radius: 20px;
        color: #0f172a;
        margin-bottom: 1.8rem;
        box-shadow: 0 12px 28px -10px rgba(30, 58, 138, 0.14);
        border: 1px solid #93c5fd;
    }
    .hero-badge {
        display: inline-block;
        background: #eff6ff;
        border: 1px solid #60a5fa;
        color: #1e40af;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.32rem 0.9rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.9rem;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #0f172a !important;
        margin: 0 0 0.5rem 0;
        line-height: 1.15;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #1e293b !important;
        margin: 0;
        max-width: 720px;
        line-height: 1.55;
    }

    /* Section Headers */
    .section-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #1d4ed8;
        margin-bottom: 0.25rem;
    }

    /* Metric Cards */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1rem;
        margin: 1.2rem 0 1.6rem 0;
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-top: 3px solid #2563eb;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    }
    .metric-label {
        font-size: 0.78rem;
        color: #475569;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #1e3a8a;
        margin-top: 0.25rem;
    }

    /* Sidebar Pipeline Steps */
    .pipeline-step {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.58rem 0.78rem;
        border-radius: 10px;
        margin-bottom: 0.48rem;
        font-size: 0.86rem;
        font-weight: 500;
        border: 1px solid #cbd5e1;
        background: #f1f5f9;
        color: #334155;
    }
    .pipeline-step.active {
        background: #dbeafe;
        border-color: #60a5fa;
        color: #1e3a8a;
        font-weight: 600;
    }
    .step-num {
        width: 22px;
        height: 22px;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.72rem;
        font-weight: 700;
        background: #cbd5e1;
        color: #1e293b;
        flex-shrink: 0;
    }
    .pipeline-step.active .step-num {
        background: #2563eb;
        color: #f8fafc;
    }

    /* Response & Report Cards */
    .output-card {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #2563eb;
        border-radius: 14px;
        padding: 1.6rem 1.9rem;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
        margin-top: 1rem;
        color: #1e293b;
    }

    /* Source Chunk Cards */
    .chunk-meta {
        display: inline-block;
        background: #dbeafe;
        color: #1e40af;
        border: 1px solid #93c5fd;
        font-size: 0.76rem;
        font-family: monospace;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
    }

    /* Architecture Step Cards */
    .arch-card {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        height: 100%;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .arch-card:hover {
        border-color: #60a5fa;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.1);
    }
    .arch-title {
        font-weight: 700;
        color: #1e3a8a;
        font-size: 0.96rem;
        margin-bottom: 0.35rem;
    }
    .arch-desc {
        font-size: 0.86rem;
        color: #334155;
        line-height: 1.5;
    }

    /* Primary Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%);
        color: #f8fafc !important;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.45rem;
        font-weight: 600;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.28);
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%);
        transform: translateY(-1px);
    }
    div.stButton > button[kind="primary"] p {
        color: #f8fafc !important;
    }

    /* Secondary / Download Buttons */
    div.stButton > button[kind="secondary"],
    div.stDownloadButton > button {
        background: #f8fafc;
        color: #1e40af !important;
        border: 1px solid #93c5fd;
        border-radius: 10px;
        font-weight: 600;
    }
    div.stButton > button[kind="secondary"] p,
    div.stDownloadButton > button p {
        color: #1e40af !important;
    }

    /* Clean subtle word-count pill */
    .wc-pill {
        font-size: 0.76rem;
        font-weight: 600;
        color: #075985;
        background: #e0f2fe;
        border: 1px solid #7dd3fc;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        display: inline-block;
        margin-top: 0.35rem;
    }

    /* Bordered input containers - soft slate tint */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #f8fafc;
        border-color: #cbd5e1;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }

    /* Inputs (text area, selectbox, text input) */
    textarea, input, div[data-baseweb="select"] > div {
        background-color: #f1f5f9 !important;
        color: #0f172a !important;
        border-color: #cbd5e1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []
if "last_report" not in st.session_state:
    st.session_state.last_report = None

# -----------------------------------------------------------------------------
# Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">Traditional RAG • LangChain • ChromaDB • Groq Llama</div>
        <h1 class="hero-title">🎯 AI Career Coach using RAG</h1>
        <p class="hero-subtitle">
            Upload your Resume and target Job Description to build a grounded RAG index for
            skill-gap analysis, tailored resume improvements, project ideas, and interview prep.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar: Settings & Pipeline Status
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ RAG Configuration")
    st.caption("Tune text chunking before building your vector index.")
    chunk_size = st.slider("Chunk size (characters)", 300, 1500, 800, 100)
    chunk_overlap = st.slider("Chunk overlap (characters)", 0, 400, 150, 50)

    st.divider()
    st.markdown("### 🔄 Pipeline Status")

    is_indexed = st.session_state.vectorstore is not None
    stages = [
        ("Load Resume & JD", True),
        ("Split into Chunks", is_indexed),
        ("Generate Embeddings", is_indexed),
        ("Store in ChromaDB", is_indexed),
        ("Retrieve Context", st.session_state.last_answer is not None),
        (
            "Generate Advice",
            st.session_state.last_answer is not None
            or st.session_state.last_report is not None,
        ),
    ]

    for idx, (label, active) in enumerate(stages, 1):
        cls = "pipeline-step active" if active else "pipeline-step"
        st.markdown(
            f"""
            <div class="{cls}">
                <span class="step-num">{idx}</span>
                <span>{label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if is_indexed:
        st.divider()
        if st.button("🗑️ Reset Index", use_container_width=True):
            st.session_state.vectorstore = None
            st.session_state.chunks = []
            st.session_state.last_answer = None
            st.session_state.last_sources = []
            st.session_state.last_report = None
            st.rerun()

# -----------------------------------------------------------------------------
# Step 1: Document Ingestion
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="section-label">Step 1 • Knowledge Base</div>',
    unsafe_allow_html=True,
)
st.markdown("### Upload Documents")

col1, col2 = st.columns(2, gap="large")

with col1:
    with st.container(border=True):
        st.markdown("#### 📄 Candidate Resume")
        resume_file = st.file_uploader(
            "Upload resume (.txt, .pdf, .docx)",
            type=["txt", "pdf", "docx"],
            key="resume",
            label_visibility="collapsed",
        )
        resume_text_input = st.text_area(
            "Or paste resume text",
            height=210,
            placeholder="Paste your resume content here if you aren't uploading a file...",
            key="resume_text",
        )
        resume_text = (
            read_uploaded_file(resume_file) if resume_file else resume_text_input
        )
        words = len(resume_text.split()) if resume_text.strip() else 0
        st.markdown(
            f'<span class="wc-pill">📝 {words:,} words loaded</span>',
            unsafe_allow_html=True,
        )

with col2:
    with st.container(border=True):
        st.markdown("#### 💼 Target Job Description")
        jd_file = st.file_uploader(
            "Upload JD (.txt, .pdf, .docx)",
            type=["txt", "pdf", "docx"],
            key="jd",
            label_visibility="collapsed",
        )
        jd_text_input = st.text_area(
            "Or paste job description",
            height=210,
            placeholder="Paste the job description here if you aren't uploading a file...",
            key="jd_text",
        )
        jd_text = read_uploaded_file(jd_file) if jd_file else jd_text_input
        jd_words = len(jd_text.split()) if jd_text.strip() else 0
        st.markdown(
            f'<span class="wc-pill">📝 {jd_words:,} words loaded</span>',
            unsafe_allow_html=True,
        )

st.write("")
btn_col, info_col = st.columns([1.2, 2.8], vertical_alignment="center")

with btn_col:
    build_clicked = st.button(
        "🚀 Build Career Coach RAG Index",
        type="primary",
        use_container_width=True,
    )

with info_col:
    if not st.session_state.vectorstore:
        st.caption(
            "Provide both documents above, then click to chunk, embed, and store them in ChromaDB."
        )
    else:
        st.caption("✅ Vector index is active and ready for questions.")

if build_clicked:
    if not resume_text.strip() or not jd_text.strip():
        st.error(
            "Please upload or paste both a Resume and a Job Description before building the index."
        )
    else:
        with st.spinner(
            "Running RAG pipeline: loading → chunking → embeddings → ChromaDB..."
        ):
            docs = create_documents(resume_text, jd_text)
            chunks = split_documents(
                docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            vectorstore = build_vectorstore(chunks)

            st.session_state.vectorstore = vectorstore
            st.session_state.chunks = chunks
            st.session_state.last_answer = None
            st.session_state.last_sources = []
            st.session_state.last_report = None

        st.toast("RAG index built successfully!", icon="✅")

# Show KPI metrics once indexed
if st.session_state.vectorstore:
    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">Indexed Documents</div>
                <div class="metric-value">2</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Total Chunks</div>
                <div class="metric-value">{len(st.session_state.chunks)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Vector Store</div>
                <div class="metric-value">ChromaDB</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# -----------------------------------------------------------------------------
# Step 2: Tabbed Workspace
# -----------------------------------------------------------------------------
tab_chat, tab_report, tab_arch = st.tabs(
    ["💬 Ask Career Coach", "📊 Full Career Report", "🧠 How RAG Works"]
)

with tab_chat:
    if st.session_state.vectorstore:
        st.markdown(
            '<div class="section-label">Step 2 • Interactive Q&A</div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Ask a Career Question")

        quick_questions = [
            "How well does this resume match the job description?",
            "What are the missing skills for this role?",
            "How can I improve this resume?",
            "Suggest 3 projects to become suitable for this role.",
            "Generate interview questions based on the skill gaps.",
        ]

        selected = st.selectbox("Choose a curated prompt", quick_questions)
        custom_question = st.text_input(
            "Or type a custom question",
            placeholder="e.g., Rewrite my top 3 bullet points to highlight cloud experience...",
        )
        final_question = (
            custom_question.strip() if custom_question.strip() else selected
        )

        if st.button("🤖 Get Career Coach Answer", type="primary"):
            with st.spinner(
                "Retrieving relevant chunks and generating grounded advice..."
            ):
                answer, sources = run_career_coach(
                    st.session_state.vectorstore,
                    resume_text,
                    jd_text,
                    final_question,
                )
            st.session_state.last_answer = answer
            st.session_state.last_sources = sources

        if st.session_state.last_answer:
            st.markdown('<div class="output-card">', unsafe_allow_html=True)
            st.markdown("#### 🎯 Career Coach Response")
            st.markdown(st.session_state.last_answer)
            st.markdown("</div>", unsafe_allow_html=True)

            st.write("")
            with st.expander(
                f"🔍 View Retrieved Context ({len(st.session_state.last_sources)} chunks)"
            ):
                for i, doc in enumerate(st.session_state.last_sources, 1):
                    st.markdown(f"**Source Chunk {i}**")
                    st.markdown(
                        f'<span class="chunk-meta">{doc.metadata}</span>',
                        unsafe_allow_html=True,
                    )
                    st.write(doc.page_content[:1200])
                    if i < len(st.session_state.last_sources):
                        st.divider()
    else:
        st.info(
            "👆 Build the RAG index in **Step 1** to unlock interactive career coaching."
        )

with tab_report:
    if st.session_state.vectorstore:
        st.markdown(
            '<div class="section-label">Step 3 • Comprehensive Analysis</div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Generate Complete Career Report")
        st.write(
            "Creates a full end-to-end breakdown covering role fit, skill gaps, resume optimizations, "
            "portfolio projects, and targeted interview preparation."
        )

        if st.button("✨ Generate Complete Report", type="primary"):
            with st.spinner("Synthesizing full RAG-based career report..."):
                report, sources = generate_complete_report(
                    st.session_state.vectorstore,
                    resume_text,
                    jd_text,
                )
            st.session_state.last_report = report

        if st.session_state.last_report:
            st.markdown('<div class="output-card">', unsafe_allow_html=True)
            st.markdown(st.session_state.last_report)
            st.markdown("</div>", unsafe_allow_html=True)

            st.write("")
            st.download_button(
                label="⬇️ Download Report (Markdown)",
                data=st.session_state.last_report,
                file_name="ai_career_coach_report.md",
                mime="text/markdown",
            )
    else:
        st.info(
            "👆 Build the RAG index in **Step 1** to generate your complete career report."
        )

with tab_arch:
    st.markdown("### 🧠 Traditional RAG Architecture")
    st.caption(
        "Every response is grounded in retrieved chunks from your uploaded documents."
    )

    arch_steps = [
        (
            "1. Load Documents",
            "Resume and JD are parsed into LangChain Document objects with source metadata.",
        ),
        (
            "2. Chunking",
            "RecursiveCharacterTextSplitter breaks long text into overlapping semantic chunks.",
        ),
        (
            "3. Embeddings",
            "HuggingFace embedding models convert each text chunk into dense numerical vectors.",
        ),
        (
            "4. Vector Store",
            "Vectors and metadata are indexed inside ChromaDB for fast similarity lookup.",
        ),
        (
            "5. Retrieval",
            "User queries are embedded and matched against ChromaDB to pull top relevant chunks.",
        ),
        (
            "6. Generation",
            "Groq Llama synthesizes actionable career advice using only the retrieved context.",
        ),
    ]

    for i in range(0, len(arch_steps), 3):
        cols = st.columns(3, gap="medium")
        for col, (title, desc) in zip(cols, arch_steps[i : i + 3]):
            with col:
                st.markdown(
                    f"""
                    <div class="arch-card">
                        <div class="arch-title">{title}</div>
                        <div class="arch-desc">{desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.write("")