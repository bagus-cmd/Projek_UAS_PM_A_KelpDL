"""
MainStreamlit_A_KelpDL.py
Chatbot RAG multi-turn (Kelompok A - KelpDL)

Pipeline retrieval sama dengan notebook:
  multilingual-e5-small + FAISS + chunk 800/150 + k=3 + batas konteks 1500 token.
Bagian generate memakai Gemini API (API key lewat Streamlit Secrets),
karena LLM lokal Qwen2.5-1.5B terlalu berat untuk Streamlit Cloud (tanpa GPU, RAM kecil).
"""

import json
import os
import re
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

# ----------------------------------------------------------------------------
# Konfigurasi (samakan dengan notebook)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DOCS_PATH = BASE_DIR / "docs_clean.json"
INDEX_PATH = BASE_DIR / "faiss_index.bin"

EMBED_MODEL = "intfloat/multilingual-e5-small"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 3
MAX_CONTEXT_TOKENS = 1500
HISTORY_TURNS = 3  # berapa giliran chat terakhir yang dikirim ke LLM

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"  # bisa diganti lewat secret GEMINI_MODEL

# TODO: tempel SYSTEM_PROMPT / prompt template dari notebook kalau berbeda.
SYSTEM_PROMPT = (
    "Kamu adalah asisten tanya jawab berbahasa Indonesia. "
    "Jawab HANYA berdasarkan konteks dokumen yang diberikan. "
    "Jika jawabannya tidak ada di konteks, katakan dengan jelas bahwa informasi "
    "tersebut tidak ditemukan di dokumen dan jangan mengarang. "
    "Jawab ringkas, jelas, dan faktual."
)

PROMPT_TEMPLATE = """{history}Konteks dokumen:
{context}

Pertanyaan: {question}

Jawaban (hanya berdasarkan konteks di atas):"""

CLARIFY_MESSAGE = (
    "Pertanyaanmu masih terlalu singkat atau kurang jelas, jadi aku belum bisa "
    "mencari dokumen yang tepat. Bisa dijelaskan lebih spesifik? Misalnya sebutkan "
    "topik atau istilah yang dimaksud, contoh: *\"Apa perbedaan machine learning "
    "dan deep learning?\"*"
)

STOPWORDS = {
    "apa", "itu", "ini", "dong", "jelaskan", "tolong", "gimana", "bagaimana",
    "kenapa", "mengapa", "sih", "yang", "dan", "ya", "kah", "dengan", "adalah",
    "tentang", "bisa", "boleh", "coba", "lagi", "kok", "nih", "deh",
}


# ----------------------------------------------------------------------------
# Loader data & model (sekali saja, di-cache)
# ----------------------------------------------------------------------------
def _normalize_docs(raw):
    """Samakan format docs_clean.json menjadi list of dict: title, url, text."""
    if isinstance(raw, dict):
        values = list(raw.values())
        raw = values if values and all(isinstance(v, dict) for v in values) else [raw]
    docs = []
    for i, d in enumerate(raw):
        if isinstance(d, str):
            d = {"text": d}
        text = (
            d.get("text") or d.get("content") or d.get("isi")
            or d.get("clean_text") or d.get("page_content") or ""
        )
        title = d.get("title") or d.get("judul") or d.get("source") or d.get("file") or f"Dokumen {i + 1}"
        url = d.get("url") or d.get("link") or d.get("sumber") or ""
        if text.strip():
            docs.append({"title": str(title), "url": str(url), "text": text})
    return docs


def _chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Chunk berbasis karakter 800/150, dipotong di batas spasi bila memungkinkan."""
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


@st.cache_resource(show_spinner="Memuat model embedding dan indeks FAISS...")
def load_resources():
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        docs = _normalize_docs(json.load(f))

    chunks = []
    for d in docs:
        for j, c in enumerate(_chunk_text(d["text"])):
            chunks.append({"title": d["title"], "url": d["url"], "chunk_id": j, "text": c})

    model = SentenceTransformer(EMBED_MODEL, device="cpu")

    note = None
    index = None
    if INDEX_PATH.exists():
        index = faiss.read_index(str(INDEX_PATH))
        if index.ntotal != len(chunks):
            note = (
                f"Jumlah vektor di faiss_index.bin ({index.ntotal}) tidak sama dengan "
                f"jumlah chunk hasil chunking ulang ({len(chunks)}). Indeks dibangun ulang "
                "otomatis supaya sumber dokumen tetap cocok."
            )
            index = None
    if index is None:
        emb = model.encode(
            ["passage: " + c["text"] for c in chunks],
            normalize_embeddings=True, batch_size=32, show_progress_bar=False,
        ).astype("float32")
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)

    return model, index, chunks, note


@st.cache_resource
def get_llm():
    from google import genai

    key = None
    try:
        key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None, None
    try:
        model_name = st.secrets["GEMINI_MODEL"]
    except Exception:
        model_name = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    return genai.Client(api_key=key), model_name


# ----------------------------------------------------------------------------
# RAG
# ----------------------------------------------------------------------------
def retrieve(query, model, index, chunks, k=TOP_K):
    q = model.encode(["query: " + query], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, k)
    results = []
    for s, i in zip(scores[0], ids[0]):
        if i < 0:
            continue
        results.append({**chunks[int(i)], "score": float(s)})
    return results


def build_context(results, tokenizer, max_tokens=MAX_CONTEXT_TOKENS):
    """Gabungkan chunk hasil retrieval dan potong di batas 1500 token."""
    parts, used = [], 0
    for n, r in enumerate(results, 1):
        block = f"[{n}] ({r['title']})\n{r['text']}"
        n_tok = len(tokenizer.encode(block, add_special_tokens=False))
        if used + n_tok > max_tokens:
            remain = max_tokens - used
            if remain > 50:
                ids = tokenizer.encode(block, add_special_tokens=False)[:remain]
                parts.append(tokenizer.decode(ids))
            break
        parts.append(block)
        used += n_tok
    return "\n\n".join(parts)


def needs_clarification(question, has_history):
    words = re.findall(r"\w+", question.lower())
    content = [w for w in words if w not in STOPWORDS]
    if not content:
        return True
    if len(words) < 3 and not has_history:
        return True
    return False


def retrieval_query(question, messages):
    """Pertanyaan lanjutan yang pendek digabung dengan pertanyaan user sebelumnya."""
    if len(question.split()) < 6:
        prev = [m["content"] for m in messages if m["role"] == "user"]
        if prev:
            return prev[-1] + " " + question
    return question


def format_history(messages):
    turns = [m for m in messages if not m.get("clarify")][-HISTORY_TURNS * 2:]
    if not turns:
        return ""
    lines = []
    for m in turns:
        who = "Pengguna" if m["role"] == "user" else "Asisten"
        lines.append(f"{who}: {m['content']}")
    return "Riwayat percakapan:\n" + "\n".join(lines) + "\n\n"


def generate_answer(question, context, history):
    client, model_name = get_llm()
    if client is None:
        return "API key Gemini belum diatur. Isi `GEMINI_API_KEY` di Streamlit Secrets."
    from google.genai import types

    prompt = PROMPT_TEMPLATE.format(history=history, context=context, question=question)
    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=700,
            ),
        )
        return (resp.text or "").strip() or "Model tidak mengembalikan jawaban. Coba ulangi pertanyaan."
    except Exception as e:  # noqa: BLE001
        return f"Gagal memanggil Gemini API: {e}"


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Chatbot RAG KelpDL", page_icon="💬", layout="centered")
st.title("💬 Chatbot RAG - KelpDL")
st.caption("Tanya jawab berbasis dokumen Wikipedia Indonesia (CC BY-SA). Jawaban hanya dari korpus.")

model, index, chunks, note = load_resources()

with st.sidebar:
    st.header("Tentang")
    st.write(
        f"Retrieval: `multilingual-e5-small` + FAISS, k={TOP_K}, chunk {CHUNK_SIZE}/{CHUNK_OVERLAP}.  \n"
        f"Total chunk: **{len(chunks)}**.  \nGenerate: Gemini API."
    )
    if note:
        st.warning(note)
    if st.button("🗑️ Reset percakapan"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("**Contoh pertanyaan**")
    st.markdown("- Apa itu kecerdasan buatan?\n- Apa bedanya machine learning dan deep learning?\n- Siapa presiden pertama Indonesia? (di luar korpus)")


def show_sources(sources):
    with st.expander("📚 Sumber dokumen"):
        for n, s in enumerate(sources, 1):
            link = f" - [{s['url']}]({s['url']})" if s["url"] else ""
            st.markdown(f"**[{n}] {s['title']}**{link}  \nskor kemiripan: `{s['score']:.3f}`")
            st.caption(s["text"][:500] + ("..." if len(s["text"]) > 500 else ""))


if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

question = st.chat_input("Tulis pertanyaanmu...")
if question:
    history_before = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if needs_clarification(question, has_history=bool(history_before)):
            answer, sources, clarify = CLARIFY_MESSAGE, [], True
            st.markdown(answer)
        else:
            with st.spinner("Mencari dokumen dan menyusun jawaban..."):
                q_ret = retrieval_query(question, history_before)
                sources = retrieve(q_ret, model, index, chunks)
                context = build_context(sources, model.tokenizer)
                answer = generate_answer(question, context, format_history(history_before))
                clarify = False
            st.markdown(answer)
            if sources:
                show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "clarify": clarify}
    )
