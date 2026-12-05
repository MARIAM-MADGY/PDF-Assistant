"""AI PDF Assistant: local OCR + embeddings/FAISS retrieval + streamed answers."""
import hashlib
from io import BytesIO

import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from llm import stream_gemini
from pdf_utils import chunk_pages, extract_pages, ocr_pdf_pages, text_quality
from retriever import EmbeddingRetriever, MODEL_NAME
import re


def extract_page_numbers(question: str) -> list[int]:
    """Find page numbers mentioned in the question (Arabic or English digits)."""
    q = question.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    found = re.findall(r"(?:page|صفحة|صفحه)\s*(?:number|no\.?|رقم)?\s*(\d{1,4})", q, flags=re.IGNORECASE)
    return sorted({int(n) for n in found})

st.set_page_config(page_title="AI PDF Assistant", page_icon="📄", layout="centered")
st.title("📄 AI PDF Assistant")
st.caption("Upload a PDF file, and it will be indexed once before searching within it using Embeddings.")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def clear_document():
    for key in ("document_id", "file_name", "pages", "chunks", "retriever", "messages", "pending_question", "generating"):
        st.session_state.pop(key, None)
    st.session_state.uploader_version = st.session_state.get("uploader_version", 0) + 1


with st.sidebar:
    st.subheader("Privacy")
    st.caption("The PDF is not saved to disk or sent in full to any AI provider. Processing and indexing happen inside your session. Only your question, recent chat history, the first two pages, and the most relevant text excerpts (including any page you ask about by number) are sent to Groq (primary) or Google Gemini (fallback) to generate the answer.")
    if st.button("Clear File and Conversation", use_container_width=True):
        clear_document()
        st.rerun()

uploaded = st.file_uploader("Upload a PDF file", type=["pdf"], key=f"pdf_uploader_{st.session_state.get('uploader_version', 0)}", disabled=st.session_state.get("generating", False))

if uploaded is None:
    st.info("Upload a PDF file to get started.")
    st.stop()

pdf_bytes = uploaded.getvalue()
document_id = hashlib.sha256(pdf_bytes).hexdigest()

if st.session_state.get("document_id") != document_id:
    try:
        with st.spinner("Extracting text and indexing the file for the first time..."):
            pages = extract_pages(uploaded)
            total_pages = len(PdfReader(BytesIO(pdf_bytes)).pages)
            extracted_text = " ".join(page["text"] for page in pages)
            if not pages or len(extracted_text) < total_pages * 80 or text_quality(extracted_text) < 0.8:
                pages = ocr_pdf_pages(pdf_bytes)
            chunks = chunk_pages(pages)
            if not chunks:
                st.error("Unable to extract text from the file. Please ensure Tesseract and the required language packs are installed.")
                st.stop()
            model = load_embedding_model()
            retriever = EmbeddingRetriever(chunks, model)
        st.session_state.document_id = document_id
        st.session_state.file_name = uploaded.name
        st.session_state.pages = pages
        st.session_state.chunks = chunks
        st.session_state.retriever = retriever
        st.session_state.messages = []
        st.session_state.generating = False
        st.session_state.pending_question = None
    except Exception as exc:
        st.error(f"Unable to prepare the file: {exc}")
        st.stop()

st.success(f"Ready: {uploaded.name} — {len(st.session_state.pages)} pages, {len(st.session_state.chunks)} indexed chunks")

for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# A two-pass flow locks the input before generation begins, preventing a new
# chat submission from interrupting the current streamed answer.
if not st.session_state.get("generating", False):
    question = st.chat_input("Ask about the file...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.pending_question = question
        st.session_state.generating = True
        st.rerun()
else:
    st.chat_input("Preparing the answer...", disabled=True)

if st.session_state.get("generating", False) and st.session_state.get("pending_question"):
    question = st.session_state.pending_question
    with st.chat_message("assistant"):
        try:
            matches = st.session_state.retriever.top_k(question, k=6)
            page_map = {p["page"]: p["text"] for p in st.session_state.pages}

            # Pages explicitly requested in the question (up to 2500 chars each)
            requested, missing = [], []
            for n in extract_page_numbers(question)[:3]:
                if n in page_map:
                    requested.append({"page": n, "text": page_map[n][:2500]})
                else:
                    missing.append(n)

            # First two pages (title, intro), trimmed
            lead_pages = sorted(st.session_state.pages, key=lambda p: p["page"])[:2]
            lead = [{"page": p["page"], "text": re.sub(r"\s+", " ", p["text"]).strip()[:1200]} for p in lead_pages]

            # Merge without duplicates (requested pages win)
            fixed = {}
            for c in requested + lead:
                fixed.setdefault(c["page"], c)

            # Skip only chunks already contained in the lead text, and pages sent in full
            requested_pages = {c["page"] for c in requested}
            lead_texts = [c["text"] for c in lead]
            retrieved = [
                m for m in matches
                if m["page"] not in requested_pages and not any(m["text"] in t for t in lead_texts)
            ]
            parts = [f"[Page {c['page']}]\n{c['text']}" for c in list(fixed.values()) + retrieved]
            if missing:
                parts.append("Note: no extractable text was found on page(s) " + ", ".join(map(str, missing)) + ".")
            context = "\n\n".join(parts)
            history = st.session_state.messages[:-1][-6:]
            answer = st.write_stream(stream_gemini(question, context, history))
            if not answer:
                answer = "No response received from the model. Please try again."

        except Exception as exc:
            answer = f"⚠️ {exc}" if exc.__class__.__name__ == "ModelBusyError" else f"An error occurred while generating the answer: {exc}"
            st.error(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.pending_question = None
    st.session_state.generating = False
    st.rerun()
