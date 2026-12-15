# Projek UAS PM_A_KelpDL - Chatbot RAG Multi-turn

Chatbot tanya jawab berbahasa Indonesia berbasis **Retrieval-Augmented Generation (RAG)**. Jawaban hanya disusun dari korpus dokumen, disertai sumber (judul, URL, potongan chunk), dan mendukung percakapan multi-turn.

- **Demo (Streamlit):** `https://<isi-link-streamlit-app>.streamlit.app`
- **Repo:** `https://github.com/<username>/Projek-UAS-PM_A_KelpDL`

## Arsitektur

```
Pertanyaan -> (query: ...) multilingual-e5-small -> FAISS top-3 chunk
           -> prompt + konteks (maks 1500 token) + riwayat chat -> Gemini API -> jawaban + sumber
```

| Komponen | Detail |
|---|---|
| Korpus | 5 artikel Wikipedia Indonesia (PDF di folder `korpus/`, metadata di `sumber.csv`) |
| Teks bersih | `docs_clean.json` |
| Chunking | 800 karakter, overlap 150 |
| Embedding | `intfloat/multilingual-e5-small` (prefix `query:` / `passage:`) |
| Vector store | FAISS (`faiss_index.bin`) |
| Retrieval | k = 3 |
| Generator | Gemini API (API key lewat Streamlit Secrets) |
| UI | Streamlit (`st.chat_input`, `st.chat_message`, `st.session_state`) |

Catatan: di notebook, generate memakai LLM lokal `Qwen/Qwen2.5-1.5B-Instruct`. Untuk aplikasi di Streamlit Cloud diganti Gemini API karena model lokal terlalu berat (tanpa GPU, RAM terbatas, ±4 menit per pertanyaan di CPU). Bagian retrieval identik dengan notebook.

## Struktur repo

```
MainStreamlit_A_KelpDL.py
Notebook_RAG_CHAT_A_KelpDL.ipynb
MODEL_RAG_CHAT_KelpDL.h5
faiss_index.bin
docs_clean.json
sumber.csv
korpus/            (5 PDF)
requirements.txt
README.md
```

## Fitur

- Chat multi-turn (riwayat di `st.session_state`, pertanyaan lanjutan pendek digabung dengan pertanyaan sebelumnya untuk retrieval).
- Sumber ditampilkan di bawah setiap jawaban (judul, URL, skor, potongan chunk).
- Penolakan pertanyaan di luar cakupan korpus (lewat prompt).
- Permintaan klarifikasi untuk pertanyaan yang terlalu pendek atau ambigu.
- Model embedding dan indeks dimuat sekali dengan `@st.cache_resource`.

## Menjalankan lokal

```bash
pip install -r requirements.txt
mkdir -p .streamlit
echo 'GEMINI_API_KEY = "isi-api-key-kamu"' > .streamlit/secrets.toml
streamlit run MainStreamlit_A_KelpDL.py
```

Jangan commit `.streamlit/secrets.toml` (masukkan ke `.gitignore`).

## Deploy ke Streamlit Cloud

1. Push repo ke GitHub (publik).
2. Di share.streamlit.io, buat app baru: pilih repo, branch `main`, main file `MainStreamlit_A_KelpDL.py`.
3. Di **Advanced settings -> Secrets**, isi:
   ```toml
   GEMINI_API_KEY = "isi-api-key-kamu"
   # opsional
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
4. Deploy. Load pertama agak lama karena mengunduh model embedding.

## Skenario uji

| # | Jenis | Contoh pertanyaan | Hasil yang diharapkan |
|---|---|---|---|
| 1 | Faktual | Apa itu kecerdasan buatan? | Jawaban + sumber relevan |
| 2 | Lintas dokumen | Apa hubungan machine learning dengan jaringan saraf tiruan? | Menggabungkan >1 dokumen |
| 3 | Di luar cakupan | Siapa pemenang Piala Dunia 2022? | Menolak, info tidak ada di dokumen |
| 4 | Ambigu | Jelaskan dong | Meminta klarifikasi |
| 5 | Follow-up | (setelah #1) Siapa tokoh pencetusnya? | Memakai konteks percakapan |

## Atribusi dan lisensi korpus

Korpus bersumber dari **Wikipedia Bahasa Indonesia** dan dilisensikan di bawah **Creative Commons Attribution-ShareAlike (CC BY-SA)**: https://creativecommons.org/licenses/by-sa/4.0/deed.id. Daftar artikel dan URL lengkap ada di `sumber.csv`. Isi tabel di bawah dari `sumber.csv`:

| Artikel | URL |
|---|---|
| Kecerdasan Buatan | https://id.wikipedia.org/wiki/Kecerdasan_buatan |
| ... | ... |

## Keterbatasan

- **Korpus tidak seimbang:** artikel *Kecerdasan Buatan* menyumbang ±70% dari seluruh chunk, sehingga retrieval cenderung condong ke artikel tersebut.
- Pertanyaan yang sangat pendek atau ambigu ditangani dengan klarifikasi sederhana berbasis aturan, belum sempurna.
- Kualitas jawaban bergantung pada LLM API dan kuota gratis Gemini.
