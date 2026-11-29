"""NoteBot — Conversational AI Document Assistant.
Production RAG Application with Multi-PDF Support, Hybrid Search, MMR, Reranking & Persistence.
"""

import io
import html
import os
import time
import hashlib
from typing import List, Tuple, Optional
import streamlit as st
from langchain_core.documents import Document

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from notebot.config.settings import (
    AppConfig,
    PROVIDER_GOOGLE,
    PROVIDER_OPENAI,
    PROVIDER_GROQ,
    PROVIDER_OPENROUTER,
    EMBED_GOOGLE,
    EMBED_OPENAI,
    EMBED_FASTEMBED,
    PROVIDER_DISPLAY_NAMES,
    DEFAULT_LLM_MODELS,
    get_provider_api_key
)
from notebot.config.logging_config import setup_logger
from notebot.utils.validators import validate_uploaded_file, sanitize_user_query
from notebot.ingestion.pdf_loader import ingest_documents, load_single_pdfhey the application only works when the document is uploaded through the dashboard "now ur task is that i want both dashboard as well as the file upload icon inside the input text field to perform the same operation both must accept the document the user can upload either throught the dashboard or through the input field both should function the same way accept the document aperform all the operations nd provide the correct  output " at last push all the changes to the github repo
from notebot.chunking.chunker import chunk_documents
from notebot.embeddings.embedding_manager import get_embedding_model
from notebot.vectorstore.faiss_manager import FAISSIndexManager
from notebot.vectorstore.persistence import (
    compute_dataset_hash,
    save_faiss_index,
    load_faiss_index,
    list_saved_indexes,
    delete_faiss_index
)
from notebot.retrieval.hybrid_search import BM25Index
from notebot.retrieval.reranker import Reranker
from notebot.retrieval.query_rewriter import resolve_search_query_heuristic
from notebot.retrieval.retriever import NoteBotRetriever
from notebot.llm.provider_manager import (
    validate_provider_key,
    classify_api_error,
    get_available_gemini_models
)
from notebot.llm.response_generator import (
    stream_rag_response,
    verify_answer_groundedness
)
from notebot.conversation.chat_history import ChatHistoryManager, DEFAULT_WELCOME_MESSAGE

logger = setup_logger("notebot.app")


# ---------------------------------------------------------------------------
# Caching Helpers: Multi-tenant safe, isolated by user key hash & content hash
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_cached_embedding_model(provider: str, key_hash: str, key: Optional[str], model_name: Optional[str] = None):
    """Caches embedding model instances per user key hash to prevent reloading and cross-user leaks."""
    return get_embedding_model(provider=provider, key=key, model_name=model_name, allow_offline_fallback=True)


@st.cache_data(show_spinner=False)
def extract_and_chunk_pdf_bytes(
    file_bytes: bytes,
    file_name: str,
    enable_ocr: bool,
    chunk_size: int,
    chunk_overlap: int
) -> List[Document]:
    """Deterministically extracts and chunks PDF bytes, caching result across Streamlit reruns."""
    docs, _, _, _, _, err = load_single_pdf(file_bytes=file_bytes, filename=file_name, enable_ocr=enable_ocr)
    if err or not docs:
        return []
    return chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, deduplicate=True)

# ---------------------------------------------------------------------------
# Streamlit Page Setup & Stitch Dark Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NoteBot - Academic Document Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Hanken+Grotesk:wght@400;500;600;700&display=swap');

    :root {
        --nb-bg: #051424;
        --nb-surface-lowest: #010f1f;
        --nb-surface-low: #0d1c2d;
        --nb-surface: #122131;
        --nb-surface-high: #1c2b3c;
        --nb-surface-highest: #273647;
        --nb-text: #d4e4fa;
        --nb-text-strong: #f8fafc;
        --nb-text-muted: #c2c6d6;
        --nb-outline: #8c909f;
        --nb-border: rgba(66, 71, 84, 0.55);
        --nb-primary: #adc6ff;
        --nb-primary-solid: #3b82f6;
        --nb-secondary: #7bd0ff;
        --nb-cyan: #38bdf8;
        --nb-tertiary: #4edea3;
        --nb-error: #ffb4ab;
        --nb-ease: cubic-bezier(0.16, 1, 0.3, 1);
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background-color: var(--nb-bg) !important;
        color: var(--nb-text) !important;
        font-family: 'Hanken Grotesk', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        /* Fade‑in for the whole app */
        animation: nbFadeIn 0.6s ease-out both;
    }
    @keyframes nbFadeIn { from { opacity: 0; } to { opacity: 1; } }
    /* Input focus transition */
    input, textarea {
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    input:focus, textarea:focus {
        border-color: #4adea3 !important;
        box-shadow: 0 0 0 2px rgba(74,222,163,0.2) !important;
    }
    /* Button hover effect */
    button {
        transition: background-color 0.3s ease, transform 0.1s ease;
    }
    button:hover {
        background-color: #4adea3 !important;
        transform: translateY(-1px);
    }
    /* File uploader slide‑up animation */
    .stFileUploader > div:first-child {
        animation: nbSlideUp 0.5s ease-out both;
    }
    @keyframes nbSlideUp { from { transform: translateY(10px); opacity: 0; } to { transform: translateY(0); opacity: 1; } }
    /* Chat input animation */
    [data-testid="stChatInput"] {
        animation: nbSlideUp 0.5s ease-out both;
    }
    /* API key input (text_input) focus styling – same as generic inputs */
    .stTextInput input {
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .stTextInput input:focus {
        border-color: #4adea3 !important;
        box-shadow: 0 0 0 2px rgba(74,222,163,0.2) !important;
    }
    /* Answer display fade‑in */
    .stChatMessage .assistant {
        animation: nbFadeIn 0.6s ease-out both;
    }


    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] span,
    [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: var(--nb-text) !important;
    }

    [data-testid="stHeader"] {
        background-color: rgba(1, 15, 31, 0.85) !important;
        backdrop-filter: blur(12px);
        border-bottom: 1px solid rgba(66, 71, 84, 0.35);
    }

    [data-testid="stSidebar"] {
        background-color: var(--nb-surface-lowest) !important;
        border-right: 1px solid rgba(66, 71, 84, 0.35) !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: var(--nb-text) !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        font-family: 'Geist', sans-serif !important;
        font-size: 0.72rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--nb-outline) !important;
        margin-top: 0.4rem;
    }

    h1, h2, h3, h4, .app-title {
        font-family: 'Geist', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: var(--nb-text-strong) !important;
    }

    p, li, span, label, div {
        overflow-wrap: break-word;
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3.5rem;
        max-width: 1080px;
    }

    /* Header */
    .app-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 4px;
        animation: nbFadeSlideUp 320ms var(--nb-ease) both;
    }
    .app-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .app-title {
        font-size: clamp(1.55rem, 2.5vw, 2.1rem);
        font-weight: 700;
        color: var(--nb-text-strong) !important;
        margin: 0;
        letter-spacing: -0.025em;
    }
    .app-badge {
        font-family: 'Geist', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--nb-secondary);
        background: var(--nb-surface-high);
        border: 1px solid rgba(123, 208, 255, 0.25);
        padding: 3px 10px;
        border-radius: 6px;
    }
    .app-subtitle {
        font-size: 0.94rem;
        color: var(--nb-text-muted) !important;
        margin-bottom: 1.25rem;
        line-height: 1.5;
    }

    /* Inputs, Selectboxes & Widgets */
    [data-baseweb="select"] > div,
    [data-testid="stTextInput"] input,
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--nb-surface-low) !important;
        color: var(--nb-text-strong) !important;
        border: 1px solid var(--nb-border) !important;
        border-radius: 8px !important;
        transition: border-color 180ms var(--nb-ease), box-shadow 180ms var(--nb-ease), background-color 180ms var(--nb-ease) !important;
    }

    [data-baseweb="select"] > div:hover,
    [data-testid="stTextInput"] input:hover,
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(56, 189, 248, 0.55) !important;
        background-color: var(--nb-surface) !important;
    }

    [data-testid="stTextInput"] input:focus {
        border-color: var(--nb-cyan) !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.3) !important;
    }

    [data-baseweb="popover"] ul,
    [data-baseweb="menu"] {
        background-color: var(--nb-surface) !important;
        border: 1px solid var(--nb-border) !important;
    }

    [data-baseweb="menu"] li {
        color: var(--nb-text) !important;
    }

    [data-baseweb="menu"] li:hover {
        background-color: var(--nb-surface-high) !important;
        color: var(--nb-text-strong) !important;
    }

    /* Universal Button Press & Smooth Transition Flow */
    .stButton > button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stFileUploaderDropzone"] button {
        position: relative;
        overflow: hidden;
        background-color: var(--nb-surface) !important;
        color: var(--nb-text-strong) !important;
        border: 1px solid var(--nb-border) !important;
        border-radius: 8px !important;
        font-family: 'Geist', sans-serif !important;
        font-weight: 500 !important;
        min-height: 42px;
        transition: transform 140ms var(--nb-ease),
                    background-color 180ms var(--nb-ease),
                    border-color 180ms var(--nb-ease),
                    box-shadow 200ms var(--nb-ease) !important;
    }

    .stButton > button:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: var(--nb-surface-high) !important;
        border-color: rgba(56, 189, 248, 0.65) !important;
        box-shadow: 0 0 16px rgba(56, 189, 248, 0.2), 0 4px 12px rgba(1, 15, 31, 0.45) !important;
        transform: translateY(-1px);
    }

    .stButton > button:active,
    [data-testid="stBaseButton-secondary"]:active,
    [data-testid="stBaseButton-primary"]:active,
    [data-testid="stFileUploaderDropzone"] button:active {
        transform: scale(0.972) translateY(0px) !important;
        background-color: var(--nb-surface-highest) !important;
        box-shadow: inset 0 2px 6px rgba(1, 15, 31, 0.6) !important;
    }

    .stButton > button:focus-visible {
        outline: none !important;
        border-color: var(--nb-cyan) !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.35) !important;
    }

    /* Dashboard Metric Cards */
    .dashboard-container {
        animation: nbFadeSlideUp 300ms var(--nb-ease) both;
    }
    .stat-box {
        background: var(--nb-surface);
        border: 1px solid var(--nb-border);
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
        transition: transform 200ms var(--nb-ease), border-color 200ms var(--nb-ease), box-shadow 220ms var(--nb-ease);
    }
    .stat-box:hover {
        transform: translateY(-2px);
        border-color: rgba(123, 208, 255, 0.45);
        box-shadow: 0 8px 20px rgba(1, 15, 31, 0.45);
    }
    .stat-label {
        font-family: 'Geist', sans-serif;
        font-size: 0.74rem;
        color: var(--nb-outline);
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .stat-value {
        font-family: 'Geist', sans-serif;
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--nb-text-strong);
    }

    /* Live Status Dot */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-family: 'Geist', sans-serif;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--nb-text-muted);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 999px;
        background-color: var(--nb-tertiary);
        display: inline-block;
        animation: nbTelemetryPulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
    }
    .status-dot.dormant {
        background-color: var(--nb-outline);
        animation: none;
    }

    /* Chat Messages & Streaming */
    [data-testid="stChatMessage"] {
        background-color: var(--nb-surface-low) !important;
        border: 1px solid var(--nb-border) !important;
        border-radius: 10px !important;
        padding: 14px 18px !important;
        margin-bottom: 12px !important;
        animation: nbFadeSlideUp 260ms var(--nb-ease) both;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span {
        color: var(--nb-text) !important;
        line-height: 1.6 !important;
    }

    [data-testid="stChatMessage"] strong {
        color: var(--nb-text-strong) !important;
    }

    [data-testid="stChatMessage"] code {
        background-color: var(--nb-surface-lowest) !important;
        color: var(--nb-primary) !important;
        padding: 2px 6px;
        border-radius: 4px;
    }

    /* Chat Input Focus Glow & Bottom Dock */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background-color: var(--nb-bg) !important;
        border-top: 1px solid rgba(66, 71, 84, 0.3) !important;
    }
    [data-testid="stChatInput"] {
        background-color: var(--nb-surface-low) !important;
        border: 1px solid rgba(66, 71, 84, 0.5) !important;
        border-radius: 10px !important;
        transition: border-color 180ms var(--nb-ease), box-shadow 200ms var(--nb-ease) !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--nb-cyan) !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.35), 0 0 20px rgba(56, 189, 248, 0.25) !important;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--nb-text-strong) !important;
        background-color: transparent !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--nb-outline) !important;
    }
    [data-testid="stChatInput"] button {
        background-color: var(--nb-primary) !important;
        color: #002e6a !important;
        border-radius: 8px !important;
        transition: transform 140ms var(--nb-ease), background-color 180ms var(--nb-ease) !important;
    }
    [data-testid="stChatInput"] button:hover {
        background-color: var(--nb-secondary) !important;
    }
    [data-testid="stChatInput"] button:active {
        transform: scale(0.94) !important;
    }

    /* Expanders & Citation Passage Cards */
    [data-testid="stExpander"] {
        background-color: var(--nb-surface) !important;
        border: 1px solid var(--nb-border) !important;
        border-radius: 8px !important;
        transition: border-color 180ms var(--nb-ease) !important;
    }
    [data-testid="stExpander"]:hover {
        border-color: rgba(123, 208, 255, 0.45) !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {
        color: var(--nb-text-strong) !important;
    }

    .passage-card {
        background: var(--nb-surface-lowest);
        border: 1px solid var(--nb-border);
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
        font-size: 0.9rem;
        line-height: 1.55;
        color: var(--nb-text) !important;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
        transition: border-color 180ms var(--nb-ease), background-color 180ms var(--nb-ease);
    }
    .passage-card:hover {
        border-color: rgba(56, 189, 248, 0.45);
        background: #041326;
    }
    .passage-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
        font-family: 'Geist', sans-serif;
        font-weight: 600;
        color: var(--nb-secondary) !important;
        margin-bottom: 8px;
        font-size: 0.82rem;
    }
    .source-badge {
        background: var(--nb-surface-high);
        color: var(--nb-primary) !important;
        border: 1px solid rgba(173, 198, 255, 0.25);
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 0.74rem;
        font-weight: 600;
        max-width: 100%;
        overflow-wrap: anywhere;
    }

    /* Alerts & Captions */
    [data-testid="stAlert"] {
        background-color: var(--nb-surface) !important;
        border: 1px solid var(--nb-border) !important;
        color: var(--nb-text) !important;
        border-radius: 8px !important;
    }
    [data-testid="stAlert"] * {
        color: var(--nb-text) !important;
    }
    [data-testid="stCaptionContainer"],
    .stCaption {
        color: var(--nb-text-muted) !important;
    }
    div[data-testid="stSpinner"] {
        display: flex !important;
        align-items: center !important;
        padding: 6px 0 !important;
    }

    @keyframes nbFadeSlideUp {
        from {
            opacity: 0;
            transform: translateY(8px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes nbTelemetryPulse {
        0%, 100% {
            opacity: 1;
            transform: scale(1);
        }
        50% {
            opacity: 0.4;
            transform: scale(1.3);
        }
    }

    /* Tablet & Mobile Responsiveness */
    @media (max-width: 1024px) {
        .main .block-container {
            padding-left: 1.25rem;
            padding-right: 1.25rem;
        }
    }

    @media (max-width: 640px) {
        .main .block-container {
            padding-top: 1rem;
            padding-left: 0.85rem;
            padding-right: 0.85rem;
        }
        .stat-box {
            padding: 12px 14px;
        }
        .stButton > button {
            width: 100%;
            min-height: 44px;
        }
        [data-testid="stChatMessage"] {
            padding: 12px !important;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("""
<div class="app-header">
    <div class="app-brand">
        <h1 class="app-title">NoteBot</h1>
        <span class="app-badge">Session Active</span>
    </div>
</div>
<p class="app-subtitle">Academic Document Intelligence &amp; Conversational RAG</p>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
import uuid

# Initialize a unique session identifier (used for isolated upload/index folders)
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Helper to get a per‑session directory inside the repo (ephemeral but isolated) 
def get_session_dir(subfolder: str) -> str:
    base = os.path.join(os.getcwd(), subfolder, st.session_state.session_id)
    os.makedirs(base, exist_ok=True)
    return base

# Ensure chat manager exists after session ID is set
if "chat_manager" not in st.session_state:
    st.session_state.chat_manager = ChatHistoryManager()

if "user_keys" not in st.session_state:
    st.session_state.user_keys = {}

if "indexed_dataset_hash" not in st.session_state:
    st.session_state.indexed_dataset_hash = None

if "retriever_instance" not in st.session_state:
    st.session_state.retriever_instance = None

if "active_documents" not in st.session_state:
    st.session_state.active_documents = []

if "show_dashboard" not in st.session_state:
    st.session_state.show_dashboard = True

if "attached_chat_files" not in st.session_state:
    st.session_state.attached_chat_files = {}


# ---------------------------------------------------------------------------
# Sidebar: Provider, Embeddings & RAG Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Model Configuration")

    # 1. LLM Provider Selection
    llm_choice = st.selectbox(
        "LLM Provider",
        options=[
            "Google Gemini (Free tier available)",
            "OpenAI (gpt-4o-mini)",
            "Groq (High-speed LLaMA-3.3)",
            "OpenRouter (Open-source models)"
        ],
        index=0,
        help="Select language model provider for conversational inference."
    )

    provider_map = {
        "Google Gemini": PROVIDER_GOOGLE,
        "OpenAI": PROVIDER_OPENAI,
        "Groq": PROVIDER_GROQ,
        "OpenRouter": PROVIDER_OPENROUTER
    }
    selected_llm_provider = next(v for k, v in provider_map.items() if llm_choice.startswith(k))

    # Direct provider instructions and portal links
    provider_links = {
        PROVIDER_GOOGLE: ("Google Gemini", "https://aistudio.google.com/app/apikey", "Free tier available"),
        PROVIDER_OPENAI: ("OpenAI", "https://platform.openai.com/api-keys", "Pay-as-you-go"),
        PROVIDER_GROQ: ("Groq", "https://console.groq.com/keys", "Ultra-fast free inference"),
        PROVIDER_OPENROUTER: ("OpenRouter", "https://openrouter.ai/keys", "Multi-model access"),
    }
    p_name, p_url, p_tier = provider_links.get(selected_llm_provider, (selected_llm_provider.title(), "", ""))

    # Retrieve key: user session input > environment variable > Streamlit secrets
    cached_user_key = st.session_state.user_keys.get(selected_llm_provider)
    default_env_key = cached_user_key or get_provider_api_key(selected_llm_provider) or ""

    llm_api_key_input = st.text_input(
        f"Enter Your {p_name} API Key",
        value=default_env_key,
        type="password",
        key=f"input_key_{selected_llm_provider}",
        help=f"Paste your personal {p_name} API key. Never shared or stored across sessions."
    )
    llm_api_key = llm_api_key_input.strip() if llm_api_key_input else None

    # Model Version Selector (Dynamically discovered from provider API when key is present, with resilient static fallback)
    if selected_llm_provider == PROVIDER_GOOGLE and llm_api_key:
        available_models = get_available_gemini_models(llm_api_key)
    else:
        available_models = DEFAULT_LLM_MODELS.get(selected_llm_provider, ["default"])

    selected_llm_model = st.selectbox(
        "Model Version",
        options=available_models,
        index=0,
        help="Select the exact model for inference. Defaults to the fastest verified production model."
    )

    # Cache user key in session state
    if llm_api_key:
        st.session_state.user_keys[selected_llm_provider] = llm_api_key
        is_valid, err_reason = validate_provider_key(selected_llm_provider, llm_api_key)
        if not is_valid:
            st.warning(err_reason)
        else:
            st.success(f"{p_name} API Key Ready")
    else:
        st.markdown(f"<small>Get your key at [{p_url}]({p_url}) ({p_tier})</small>", unsafe_allow_html=True)
        st.warning(f"API Key required for {p_name}.")

    st.markdown("---")
    st.header("Embedding Configuration")

    # 2. Independent Embedding Provider Selection
    embed_choice = st.selectbox(
        "Embedding Provider",
        options=[
            "FastEmbed (Local Offline - Zero Cost & Highly Reliable)",
            "Google Gemini (gemini-embedding-001 / embedding-001)",
            "OpenAI (text-embedding-3-small)"
        ],
        index=0 if selected_llm_provider in [PROVIDER_GROQ, PROVIDER_OPENROUTER] else (1 if selected_llm_provider == PROVIDER_GOOGLE else 2),
        help="FastEmbed runs offline on CPU at 100% zero cost. Or select a cloud embedding provider."
    )

    embed_provider_map = {
        "FastEmbed": EMBED_FASTEMBED,
        "Google Gemini": EMBED_GOOGLE,
        "OpenAI": EMBED_OPENAI
    }
    selected_embed_provider = next(v for k, v in embed_provider_map.items() if embed_choice.startswith(k))

    embed_api_key = None
    if selected_embed_provider == EMBED_FASTEMBED:
        st.caption("**FastEmbed Active:** Runs 100% offline on CPU. Zero API cost and no rate limits.")
    else:
        # Check if user already provided key for this provider
        cached_embed_key = (
            llm_api_key if selected_llm_provider == selected_embed_provider
            else st.session_state.user_keys.get(selected_embed_provider)
            or get_provider_api_key(selected_embed_provider)
            or ""
        )
        embed_key_input = st.text_input(
            f"{selected_embed_provider.title()} Embedding Key",
            value=cached_embed_key,
            type="password",
            key=f"input_embed_key_{selected_embed_provider}",
            help=f"API Key for {selected_embed_provider.title()} embeddings."
        )
        embed_api_key = embed_key_input.strip() if embed_key_input else None
        if embed_api_key:
            st.session_state.user_keys[selected_embed_provider] = embed_api_key
        elif selected_llm_provider == selected_embed_provider:
            embed_api_key = llm_api_key

    st.markdown("---")
    st.header("Retrieval and Ingestion Settings")

    retrieval_mode = st.selectbox(
        "Retrieval Strategy",
        options=[
            "Similarity Search (Fastest)",
            "MMR - Diverse Results (Reduces Redundancy)",
            "Hybrid Search (BM25 Keyword + FAISS Dense)"
        ],
        index=0,
        help="Select how NoteBot searches and retrieves document passages."
    )
    mode_key = "similarity"
    if "MMR" in retrieval_mode:
        mode_key = "mmr"
    elif "Hybrid" in retrieval_mode:
        mode_key = "hybrid"

    top_k = st.slider("Top-K Retrieved Passages", min_value=2, max_value=8, value=4, step=1)
    enable_reranker = st.checkbox("Enable FlashRank Cross-Encoder Reranker", value=False, help="Reranks candidate chunks with a local neural model for higher precision.")
    enable_ocr = st.checkbox("Enable OCR Fallback for Scanned Pages", value=False, help="Attempts OCR extraction if a PDF page contains no extractable text.")

    with st.expander("Advanced Chunking Parameters"):
        chunk_size = st.slider("Chunk Size (characters)", min_value=400, max_value=2000, value=1000, step=100)
        chunk_overlap = st.slider("Chunk Overlap (characters)", min_value=0, max_value=400, value=150, step=25)

    st.markdown("---")
    st.header("Document Management")
    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or multiple PDF documents (notes, textbooks, reports)."
    )

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.chat_manager.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Check Missing API Keys
# ---------------------------------------------------------------------------
if not llm_api_key:
    st.info(
        "**Welcome to NoteBot.** Please enter your API key in the sidebar to get started.\n\n"
        "**Need an API Key?**\n"
        "- **Google Gemini (Recommended):** Free tier at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)\n"
        "- **Groq:** Ultra-fast free inference at [console.groq.com/keys](https://console.groq.com/keys)\n"
        "- **OpenAI:** [platform.openai.com/api-keys](https://platform.openai.com/api-keys)\n"
        "- **OpenRouter:** [openrouter.ai/keys](https://openrouter.ai/keys)\n\n"
        "*Your API key stays strictly in your private session memory and is never shared, stored, or committed.*"
    )
    st.stop()

if selected_embed_provider != EMBED_FASTEMBED and not embed_api_key:
    st.warning(
        f"Please enter an API key for {selected_embed_provider.title()} embeddings in the sidebar, "
        "or select **FastEmbed (Local Offline)** which is 100% free and requires no key."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Inline Chat Input with Built-in File Attachment Icon
# ---------------------------------------------------------------------------
chat_submission = st.chat_input(
    "Ask NoteBot a question or attach PDFs...",
    accept_file="multiple",
    file_type=["pdf"],
    key="main_chat_input"
)

submitted_text = None
_new_inline_files_attached = False
if chat_submission is not None:
    if isinstance(chat_submission, str):
        submitted_text = chat_submission
    else:
        submitted_text = getattr(chat_submission, "text", "") or ""
        attached_files = getattr(chat_submission, "files", None) or []
        for af in attached_files:
            af_bytes = af.getvalue()
            is_valid, val_err = validate_uploaded_file(af.name, af_bytes)
            if not is_valid:
                st.error(val_err)
                st.stop()
            if af.name not in st.session_state.attached_chat_files:
                _new_inline_files_attached = True
            st.session_state.attached_chat_files[af.name] = af_bytes


# If new files were attached via chat input without a text message, rerun so
# the ingestion pipeline sees them before the user's next query.
if _new_inline_files_attached and not (submitted_text and submitted_text.strip()):
    st.rerun()


# ---------------------------------------------------------------------------
# Ingestion, Chunking & Persistent Vector Store Pipeline
# ---------------------------------------------------------------------------
combined_files_map = {}
if uploaded_files:
    for f in uploaded_files:
        f_bytes = f.getvalue()
        is_valid, val_err = validate_uploaded_file(f.name, f_bytes)
        if not is_valid:
            st.error(val_err)
            st.stop()
        combined_files_map[f.name] = f_bytes

for fname, fbytes in st.session_state.attached_chat_files.items():
    if fname not in combined_files_map:
        combined_files_map[fname] = fbytes

if combined_files_map:
    valid_file_payloads = list(combined_files_map.items())

    # Compute dataset hash for persistence
    files_info = [{"name": name, "size": len(b)} for name, b in valid_file_payloads]
    embed_signature = f"{selected_embed_provider}_{chunk_size}_{chunk_overlap}"
    dataset_hash = compute_dataset_hash(files_info, embed_signature)

    storage_dir = get_session_dir(os.path.join("data", "indexes"))

    # Check if index needs rebuilding or can be loaded from persistence/memory
    if st.session_state.indexed_dataset_hash != dataset_hash:
        with st.spinner("Processing documents & building vector store..."):
            try:
                t0_embed = time.perf_counter()
                # Initialize Embedding Model with isolated user key hashing
                embed_key_hash = hashlib.sha256((embed_api_key or "").encode()).hexdigest() if embed_api_key else "none"
                embedding_model = get_cached_embedding_model(
                    provider=selected_embed_provider,
                    key_hash=embed_key_hash,
                    key=embed_api_key,
                    model_name=None
                )
                logger.info(f"Embedding model ready in {(time.perf_counter() - t0_embed)*1000:.1f}ms")

                # Attempt to load persisted index from disk
                t0_load = time.perf_counter()
                loaded_faiss = load_faiss_index(storage_dir, dataset_hash, embedding_model)

                if loaded_faiss is not None:
                    manager = FAISSIndexManager(vector_store=loaded_faiss, embeddings=embedding_model)
                    all_docs = manager.get_all_documents()
                    st.toast(f"Loaded persistent index from disk ({len(all_docs)} chunks)")
                    logger.info(f"Loaded persistent index in {(time.perf_counter() - t0_load)*1000:.1f}ms")
                else:
                    # Ingest and extract text with per-document caching
                    t0_ingest = time.perf_counter()
                    all_docs = []
                    for name, b in valid_file_payloads:
                        chunks = extract_and_chunk_pdf_bytes(
                            file_bytes=b,
                            file_name=name,
                            enable_ocr=enable_ocr,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap
                        )
                        all_docs.extend(chunks)

                    if not all_docs:
                        st.error("No readable text could be extracted from the uploaded document(s). If this is a scanned document, enable OCR in the sidebar.")
                        st.stop()

                    logger.info(f"Ingested and chunked {len(all_docs)} chunks in {(time.perf_counter() - t0_ingest)*1000:.1f}ms")

                    # Build FAISS vector store
                    t0_faiss = time.perf_counter()
                    manager = FAISSIndexManager.from_documents(all_docs, embedding_model)
                    logger.info(f"Built FAISS index in {(time.perf_counter() - t0_faiss)*1000:.1f}ms")

                    # Persist index to disk
                    save_metadata = {
                        "dataset_hash": dataset_hash,
                        "files": [name for name, _ in valid_file_payloads],
                        "total_chunks": len(all_docs),
                        "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap,
                        "embedding_provider": selected_embed_provider
                    }
                    save_faiss_index(manager.vector_store, save_metadata, storage_dir, dataset_hash)

                # Build BM25 index for Hybrid Search
                bm25_idx = BM25Index(all_docs)

                # Initialize unified NoteBotRetriever (reranker is lazily loaded)
                reranker_instance = Reranker() if enable_reranker else None
                st.session_state.retriever_instance = NoteBotRetriever(
                    index_manager=manager,
                    bm25_index=bm25_idx,
                    reranker=reranker_instance
                )

                st.session_state.active_documents = all_docs
                st.session_state.indexed_dataset_hash = dataset_hash

            except Exception as e:
                err_msg = classify_api_error(e).lstrip("\u274c ").strip()
                st.error(f"Error during document ingestion or index creation: {err_msg}")
                st.stop()

    # Document Metrics Dashboard (Collapsible via Hide/Show Toggle)
    docs_count = len(valid_file_payloads)
    total_chunks = len(st.session_state.active_documents)
    unique_sources = list({d.metadata.get("source", "Doc") for d in st.session_state.active_documents})

    dash_header_col, dash_toggle_col = st.columns([3, 1])
    with dash_header_col:
        dot_cls = "status-dot" if st.session_state.show_dashboard else "status-dot dormant"
        status_label = "Live Metrics" if st.session_state.show_dashboard else "Dashboard Hidden"
        st.markdown(
            f'<div class="status-pill"><span class="{dot_cls}"></span><span>{status_label}</span></div>',
            unsafe_allow_html=True
        )
    with dash_toggle_col:
        toggle_label = "Hide Metrics Dashboard" if st.session_state.show_dashboard else "Show Metrics Dashboard"
        if st.button(toggle_label, key="toggle_dashboard_btn", use_container_width=True):
            st.session_state.show_dashboard = not st.session_state.show_dashboard
            st.rerun()

    if st.session_state.show_dashboard:
        st.markdown('<div class="dashboard-container">', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">Active Documents</div>
                <div class="stat-value">{docs_count} <span style="font-size:0.78rem;font-weight:500;color:#4edea3;">Indexed in Vector DB</span></div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">Indexed Chunks</div>
                <div class="stat-value">{total_chunks:,} <span style="font-size:0.78rem;font-weight:500;color:#8c909f;">Chunks total</span></div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">Retrieval Pipeline</div>
                <div class="stat-value" style="color:#7bd0ff;">{mode_key.upper()} <span style="font-size:0.78rem;font-weight:500;color:#4edea3;">Active</span></div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Quick Study Action Buttons
    st.caption("**Quick Study Prompts:** Select a prompt below to ask NoteBot:")
    qcol1, qcol2, qcol3 = st.columns(3)
    preset_query = None
    if qcol1.button("Comprehensive Summary", use_container_width=True):
        preset_query = "Provide a comprehensive pedagogical summary of the key concepts and topics in these documents."
    if qcol2.button("Key Definitions & Terms", use_container_width=True):
        preset_query = "List and thoroughly define all core technical terms and concepts found in the document(s)."
    if qcol3.button("Practice Study Quiz", use_container_width=True):
        preset_query = "Generate 3 detailed exam-style study questions with complete answers based strictly on the text."

    # Render Chat History
    for msg in st.session_state.chat_manager.get_messages():
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("View Retrieved Source Citations & Passages"):
                    for i, src in enumerate(msg["sources"], 1):
                        source_file = html.escape(src.get("source", "Unknown"))
                        page_num = src.get("page", 1)
                        chunk_id = html.escape(src.get("chunk_id", f"c{i}"))
                        safe_text = html.escape(src.get("content", ""))
                        st.markdown(f"""
                        <div class="passage-card">
                            <div class="passage-header">
                                <span>Passage {i} &bull; Page {page_num}</span>
                                <span class="source-badge">{source_file}</span>
                            </div>
                            {safe_text}
                        </div>
                        """, unsafe_allow_html=True)

    # Active Query from Inline Chat Input or Quick Study Prompt
    active_query = (submitted_text.strip() if submitted_text else None) or preset_query

    if active_query:
        clean_query = sanitize_user_query(active_query)

        # Append user message
        st.session_state.chat_manager.add_user_message(clean_query)
        with st.chat_message("user"):
            st.markdown(clean_query)

        # Generate Assistant Response
        with st.chat_message("assistant"):
            try:
                t_query_start = time.perf_counter()

                # 1. Resolve search query (zero-latency heuristic anchor)
                retrieval_query = resolve_search_query_heuristic(
                    st.session_state.chat_manager.get_messages(),
                    clean_query
                )

                # 2. Retrieve relevant documents using chosen strategy
                t0_retrieval = time.perf_counter()
                retriever: NoteBotRetriever = st.session_state.retriever_instance
                retrieved_chunks = retriever.retrieve(
                    query=retrieval_query,
                    top_k=top_k,
                    mode=mode_key,
                    enable_reranker=enable_reranker
                )
                t_retrieval = time.perf_counter() - t0_retrieval

                # 3. Stream Response
                stream_gen = stream_rag_response(
                    provider=selected_llm_provider,
                    api_key=llm_api_key,
                    query=clean_query,
                    documents=retrieved_chunks,
                    chat_history=st.session_state.chat_manager.get_messages(),
                    model_override=selected_llm_model
                )

                full_response = st.write_stream(stream_gen)
                t_total_response = time.perf_counter() - t_query_start
                logger.info(
                    f"RAG query completed in {t_total_response:.3f}s "
                    f"(Retrieval: {t_retrieval*1000:.1f}ms, Provider: {selected_llm_provider}, Model: {selected_llm_model})"
                )

                # 4. Source Attribution & Grounding Verification
                source_records = [
                    {
                        "source": doc.metadata.get("source", "Document"),
                        "page": doc.metadata.get("page", 1),
                        "chunk_id": doc.metadata.get("chunk_id", f"c{i}"),
                        "content": doc.page_content
                    }
                    for i, doc in enumerate(retrieved_chunks)
                ]

                with st.expander("View Retrieved Source Citations & Passages"):
                    for i, src in enumerate(source_records, 1):
                        source_file = html.escape(src["source"])
                        page_num = src["page"]
                        safe_text = html.escape(src["content"])
                        st.markdown(f"""
                        <div class="passage-card">
                            <div class="passage-header">
                                <span>Passage {i} | Page {page_num}</span>
                                <span class="source-badge">{source_file}</span>
                            </div>
                            {safe_text}
                        </div>
                        """, unsafe_allow_html=True)

                # Grounding check
                grounding_check = verify_answer_groundedness(full_response, retrieved_chunks)
                grounding_badge = ""
                if grounding_check["verified_citations"]:
                    verified_count = len(grounding_check["verified_citations"])
                    grounding_badge = f" | Verified {verified_count} citation(s)"

                st.caption(f"Responded in **{t_total_response:.2f}s** (Retrieval: {t_retrieval*1000:.0f}ms){grounding_badge}")

                # Store response in chat memory
                st.session_state.chat_manager.add_assistant_message(full_response, sources=source_records)

            except Exception as e:
                st.session_state.chat_manager.pop_last_user_message()
                st.error(classify_api_error(e).lstrip("\u274c ").strip())

else:
    if submitted_text and submitted_text.strip():
        st.warning("Please attach a PDF using the file icon in the input box or upload one in the sidebar before asking a question.")

    # Landing instructions — only show when no files are present anywhere
    if not st.session_state.attached_chat_files:
        st.info("Attach a PDF directly in the input bar below or upload documents in the sidebar to start your study session.")

        st.markdown("""
    ### NoteBot Capabilities
    - **Multi-Document Ingestion**: Upload multiple textbooks, research papers, or study notes simultaneously.
    - **Decoupled Embeddings**: Choose between Google Gemini embeddings, OpenAI embeddings, or **100% Free Offline FastEmbed**.
    - **Advanced Retrieval Strategies**:
      - **Standard Vector Similarity**: Ultra-fast cosine/L2 semantic search.
      - **MMR (Maximum Marginal Relevance)**: Promotes informational diversity and eliminates repetitive chunks.
      - **Hybrid Search (BM25 + FAISS)**: Fuses keyword precision with dense neural semantic understanding via Reciprocal Rank Fusion (RRF).
      - **Cross-Encoder Reranker**: Optional neural reranking powered by FlashRank.
    - **Persistent FAISS Storage**: Automatically saves vector stores to disk with content hashes for 0ms reloading on future sessions.
    - **Zero Hallucination & Grounded Citations**: Automatic source citation validation referencing exact document names and page numbers.
    """)
