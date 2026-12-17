"""
MainStreamlit_A_KelpDL.py
Chatbot RAG multi-turn (Kelompok A - KelpDL)

Pipeline retrieval sama persis dengan notebook:
  chunking 800/150 (pecah_teks), multilingual-e5-small + FAISS (cosine), k=3,
  batas konteks 1500 token, SYSTEM_PROMPT dan format prompt yang sama.
Tambahan di aplikasi: diversifikasi dokumen pada top-k (retrieve_diverse) dan penulisan ulang
pertanyaan lanjutan menjadi pertanyaan mandiri (rewrite_question) untuk percakapan multi-turn.
Bagian generate memakai Gemini API (API key lewat Streamlit Secrets), karena LLM lokal
Qwen2.5-1.5B-Instruct terlalu berat untuk Streamlit Cloud (tanpa GPU, RAM kecil).
"""

import json
import os
import re
from pathlib import Path

import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer

# ----------------------------------------------------------------------------
# Konfigurasi (sama dengan notebook)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DOCS_PATH = BASE_DIR / "docs_clean.json"
INDEX_PATH = BASE_DIR / "faiss_index.bin"

EMB_NAME = "intfloat/multilingual-e5-small"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 3
POOL_K = 10            # kandidat awal sebelum diversifikasi dokumen
DIVERSITY_MARGIN = 0.05  # dokumen lain ikut diambil jika skornya dekat dengan skor tertinggi
MAX_CONTEXT_TOKENS = 1500
HISTORY_TURNS = 3  # jumlah giliran chat terakhir yang ikut dikirim ke LLM

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"  # bisa diganti lewat secret GEMINI_MODEL

SYSTEM_PROMPT = (
    "Kamu adalah asisten yang menjawab pertanyaan dalam bahasa Indonesia HANYA berdasarkan KONTEKS yang diberikan. "
    "Jika jawabannya tidak ada di konteks, jawab persis: \"Maaf, informasi tersebut tidak ditemukan dalam dokumen.\" "
    "Jika pertanyaan tidak jelas, minta pengguna memperjelas pertanyaannya. "
    "Jawab singkat, jelas, dan jangan menambahkan informasi di luar konteks."
)

CLARIFY_MESSAGE = (
    "Pertanyaanmu masih terlalu singkat atau kurang jelas, jadi aku belum bisa mencari "
    "dokumen yang tepat. Bisa dijelaskan lebih spesifik? Misalnya sebutkan topik atau "
    "istilah yang dimaksud, contoh: *\"Apa perbedaan pembelajaran mesin dan penggalian data?\"*"
)

STOPWORDS = {
    "apa", "itu", "ini", "dong", "jelaskan", "tolong", "gimana", "bagaimana",
    "kenapa", "mengapa", "sih", "yang", "dan", "ya", "kah", "dengan", "adalah",
    "tentang", "bisa", "boleh", "coba", "lagi", "kok", "nih", "deh",
}


# ----------------------------------------------------------------------------
# Chunking (salinan dari notebook)
# ----------------------------------------------------------------------------
def pecah_teks(teks, ukuran=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Pecah teks menjadi chunk ~'ukuran' karakter dengan 'overlap', memotong di batas kalimat/spasi."""
    hasil, mulai, n = [], 0, len(teks)
    while mulai < n:
        akhir = min(mulai + ukuran, n)
        if akhir < n:
            batas = max(teks.rfind(". ", mulai, akhir), teks.rfind("\n", mulai, akhir))
            if batas > mulai + ukuran // 2:
                akhir = batas + 1
            else:
                sp = teks.rfind(" ", mulai, akhir)
                if sp > mulai:
                    akhir = sp
        potongan = teks[mulai:akhir].strip()
        if potongan:
            hasil.append((mulai, potongan))
        if akhir >= n:
            break
        mulai = max(akhir - overlap, mulai + 1)
    return hasil


def buat_chunks(docs, ukuran=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    out = []
    for d in docs:
        for j, (start, potongan) in enumerate(pecah_teks(d["text"], ukuran, overlap)):
            out.append({"chunk_id": f'{d["doc_id"]}-C{j:03d}', "doc_id": d["doc_id"],
                        "file": d["file"], "judul": d["judul"], "url": d["url"],
                        "start": start, "text": potongan})
    return out


def _normalize_docs(raw):
    """Samakan format docs_clean.json menjadi list of dict: doc_id, file, judul, url, text."""
    if isinstance(raw, dict):
        values = list(raw.values())
        raw = values if values and all(isinstance(v, dict) for v in values) else [raw]
    docs = []
    for i, d in enumerate(raw):
        if isinstance(d, str):
            d = {"text": d}
        text = d.get("text") or d.get("content") or d.get("isi") or d.get("clean_text") or ""
        if not text.strip():
            continue
        docs.append({
            "doc_id": str(d.get("doc_id") or f"D{i + 1:02d}"),
            "file": str(d.get("file") or ""),
            "judul": str(d.get("judul") or d.get("title") or f"Dokumen {i + 1}"),
            "url": str(d.get("url") or d.get("link") or ""),
            "text": text,
        })
    return docs


# ----------------------------------------------------------------------------
# Loader data & model (sekali saja, di-cache)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model embedding dan indeks FAISS...")
def load_resources():
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        docs = _normalize_docs(json.load(f))
    chunks = buat_chunks(docs)

    embedder = SentenceTransformer(EMB_NAME, device="cpu")

    note, index = None, None
    if INDEX_PATH.exists():
        index = faiss.read_index(str(INDEX_PATH))
        if index.ntotal != len(chunks):
            note = (
                f"Jumlah vektor di faiss_index.bin ({index.ntotal}) tidak sama dengan jumlah "
                f"chunk ({len(chunks)}). Indeks dibangun ulang otomatis."
            )
            index = None
    if index is None:
        emb = embedder.encode(
            ["passage: " + c["text"] for c in chunks],
            normalize_embeddings=True, batch_size=32, show_progress_bar=False,
        ).astype("float32")
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)

    return embedder, index, chunks, note


@st.cache_resource
def get_llm():
    from google import genai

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
def retrieve(query, embedder, index, chunks, k=TOP_K):
    """Kembalikan k chunk paling mirip beserta skor dan metadata sumbernya."""
    q = embedder.encode(["query: " + query], normalize_embeddings=True).astype("float32")
    skor, idx = index.search(q, k)
    return [{**chunks[int(i)], "score": float(s)} for s, i in zip(skor[0], idx[0]) if i >= 0]


def retrieve_diverse(query, embedder, index, chunks, k=TOP_K, pool=POOL_K, margin=DIVERSITY_MARGIN):
    """Tetap k chunk, tetapi chunk terbaik dari tiap dokumen yang skornya dekat dengan skor tertinggi
    diprioritaskan. Berguna untuk pertanyaan lintas dokumen, karena satu artikel besar
    (Kecerdasan buatan, 70% chunk) bisa memenuhi semua slot top-k."""
    kandidat = retrieve(query, embedder, index, chunks, k=pool)
    if not kandidat:
        return []
    batas = kandidat[0]["score"] - margin
    terpilih, dokumen = [], set()
    for c in kandidat:  # tahap 1: chunk terbaik per dokumen yang skornya dekat dengan yang teratas
        if c["doc_id"] not in dokumen and c["score"] >= batas:
            terpilih.append(c)
            dokumen.add(c["doc_id"])
        if len(terpilih) == k:
            break
    for c in kandidat:  # tahap 2: isi slot sisa berdasarkan skor
        if len(terpilih) >= k:
            break
        if c not in terpilih:
            terpilih.append(c)
    return sorted(terpilih, key=lambda c: -c["score"])


def susun_konteks(hasil, tokenizer, max_tokens=MAX_CONTEXT_TOKENS):
    """Gabungkan chunk bernomor, berhenti bila melewati batas token konteks."""
    blok, total = [], 0
    for i, h in enumerate(hasil, 1):
        teks = f"[{i}] (Sumber: {h['judul']}) {h['text']}"
        n = len(tokenizer.encode(teks, add_special_tokens=False))
        if total + n > max_tokens:
            break
        blok.append(teks)
        total += n
    return "\n\n".join(blok)


def needs_clarification(question, has_history):
    words = re.findall(r"\w+", question.lower())
    content = [w for w in words if w not in STOPWORDS]
    if not content:
        return True
    return len(words) < 3 and not has_history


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
    lines = [f"{'Pengguna' if m['role'] == 'user' else 'Asisten'}: {m['content']}" for m in turns]
    return "RIWAYAT PERCAKAPAN:\n" + "\n".join(lines) + "\n\n"


def rewrite_question(question, messages):
    """Ubah pertanyaan lanjutan (mis. 'Kapan bidang ini didirikan?') menjadi pertanyaan mandiri
    memakai riwayat percakapan, supaya retrieval dan jawaban memakai topik yang benar."""
    history = format_history(messages)
    if not history:
        return question
    client, model_name = get_llm()
    if client is None:
        return retrieval_query(question, messages)
    from google.genai import types

    prompt = (
        f"{history}PERTANYAAN LANJUTAN: {question}\n\n"
        "Tulis ulang pertanyaan lanjutan di atas menjadi satu pertanyaan mandiri dalam bahasa Indonesia "
        "yang lengkap, dengan menyebut topik yang dimaksud dari riwayat percakapan. "
        "Jika pertanyaan sudah jelas dan berdiri sendiri, tulis ulang apa adanya. "
        "Jawab hanya dengan satu kalimat pertanyaan, tanpa penjelasan."
    )
    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=100),
        )
        hasil = (resp.text or "").strip().split("\n")[0].strip().strip('"').strip()
        return hasil or retrieval_query(question, messages)
    except Exception:  # noqa: BLE001
        return retrieval_query(question, messages)


def generate_answer(question, konteks, history):
    client, model_name = get_llm()
    if client is None:
        return "API key Gemini belum diatur. Isi `GEMINI_API_KEY` di Streamlit Secrets."
    from google.genai import types

    prompt = f"{history}KONTEKS:\n{konteks}\n\nPERTANYAAN: {question}\n\nJAWABAN:"
    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=0.0, max_output_tokens=700,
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
st.caption("Tanya jawab berbasis 5 artikel Wikipedia Indonesia (CC BY-SA). Jawaban hanya dari korpus.")

embedder, index, chunks, note = load_resources()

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
    st.markdown(
        "- Apa perbedaan pembelajaran mesin dan penggalian data?\n"
        "- Apa hubungan antara pembelajaran mendalam, pembelajaran mesin, dan kecerdasan buatan?\n"
        "- Apa itu halusinasi pada model bahasa besar?\n"
        "- Siapa presiden pertama Indonesia? (di luar korpus)"
    )


def show_sources(sources):
    with st.expander("📚 Sumber dokumen"):
        for n, s in enumerate(sources, 1):
            link = f" - [{s['url']}]({s['url']})" if s["url"] else ""
            st.markdown(f"**[{n}] {s['judul']}**{link}  \nskor kemiripan: `{s['score']:.3f}`")
            st.caption(s["text"][:500] + ("..." if len(s["text"]) > 500 else ""))


if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m.get("standalone"):
            st.caption(f"🔎 Pertanyaan dipahami sebagai: {m['standalone']}")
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
            answer, sources, clarify, standalone = CLARIFY_MESSAGE, [], True, question
            st.markdown(answer)
        else:
            with st.spinner("Mencari dokumen dan menyusun jawaban..."):
                standalone = rewrite_question(question, history_before)
                sources = retrieve_diverse(standalone, embedder, index, chunks)
                konteks = susun_konteks(sources, embedder.tokenizer)
                answer = generate_answer(standalone, konteks, format_history(history_before))
                clarify = False
            if standalone.strip().lower() != question.strip().lower():
                st.caption(f"🔎 Pertanyaan dipahami sebagai: {standalone}")
            st.markdown(answer)
            if sources:
                show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "clarify": clarify,
         "standalone": None if clarify or standalone.strip().lower() == question.strip().lower() else standalone}
    )
