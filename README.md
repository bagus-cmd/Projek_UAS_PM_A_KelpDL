# Projek UAS PM_A_KelpDL - Chatbot RAG Multi-turn

Chatbot tanya jawab berbahasa Indonesia berbasis **Retrieval-Augmented Generation (RAG)**. Jawaban hanya disusun dari korpus dokumen, disertai sumber (judul, URL, potongan chunk), dan mendukung percakapan multi-turn.

- **Demo (Streamlit):** https://projek-uaspmakelpdl-lgbgyczgm7zkztfjygd9ir.streamlit.app/
- **Repo:** https://github.com/bagus-cmd/Projek-_UAS_PM_A_KelpDL

## Arsitektur

```
Pertanyaan -> (query: ...) multilingual-e5-small -> FAISS top-3 chunk
           -> prompt + konteks (maks 1500 token) + riwayat chat -> Gemini API -> jawaban + sumber
```

| Komponen | Detail |
|---|---|
| Korpus | 5 artikel Wikipedia Indonesia (PDF di folder `korpus/`, metadata di `sumber.csv`) |
| Teks bersih | `docs_clean.json` |
| Chunking | 800 karakter, overlap 150 (263 chunk) |
| Embedding | `intfloat/multilingual-e5-small` (prefix `query:` / `passage:`) |
| Vector store | FAISS (`faiss_index.bin`) |
| Retrieval | k = 3, dengan diversifikasi dokumen (chunk terbaik dari dokumen lain yang skornya dekat ikut diambil) |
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

- Retrieval lintas dokumen: dari 10 kandidat, chunk terbaik tiap dokumen yang skornya berselisih ≤0,05 dari skor tertinggi diprioritaskan, agar artikel besar tidak menguasai semua slot k=3.
- Chat multi-turn: riwayat disimpan di `st.session_state`, dan pertanyaan lanjutan (mis. "Kapan bidang ini didirikan?") ditulis ulang oleh LLM menjadi pertanyaan mandiri sebelum retrieval. Pertanyaan hasil tulis ulang ditampilkan di atas jawaban.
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
| 1 | Faktual | Apa perbedaan pembelajaran mesin dan penggalian data? | Jawaban + sumber relevan |
| 2 | Lintas dokumen | Apa hubungan antara pembelajaran mendalam, pembelajaran mesin, dan kecerdasan buatan? | Menggabungkan >1 dokumen |
| 3 | Di luar cakupan | Siapa pemenang Piala Dunia 2022? | Menolak, info tidak ada di dokumen |
| 4 | Ambigu | Jelaskan dong | Meminta klarifikasi |
| 5 | Follow-up | (setelah "Apa itu kecerdasan buatan?") Kapan bidang ini didirikan? | Memakai konteks percakapan (1956) |

## Atribusi dan lisensi korpus

Korpus bersumber dari **Wikipedia Bahasa Indonesia** dan dilisensikan di bawah **Creative Commons Attribution-ShareAlike (CC BY-SA)**: https://creativecommons.org/licenses/by-sa/4.0/deed.id. Daftar artikel dan URL lengkap ada di `sumber.csv`. Artikel yang dipakai:

| Artikel | URL |
|---|---|
| Kecerdasan buatan | https://id.wikipedia.org/wiki/Kecerdasan_buatan |
| Pembelajaran mesin | https://id.wikipedia.org/wiki/Pembelajaran_mesin |
| Pemelajaran dalam | https://id.wikipedia.org/wiki/Pembelajaran_mendalam |
| Jaringan saraf tiruan | https://id.wikipedia.org/wiki/Jaringan_saraf_tiruan |
| Model bahasa besar | https://id.wikipedia.org/wiki/Model_bahasa_besar |

## Keterbatasan

- **Korpus tidak seimbang:** artikel *Kecerdasan buatan* menyumbang ±70% dari seluruh chunk (185 dari 263 chunk), sehingga retrieval cenderung condong ke artikel tersebut.
- Pertanyaan yang sangat pendek atau ambigu ditangani dengan klarifikasi sederhana berbasis aturan, belum sempurna.
- Kualitas jawaban bergantung pada LLM API dan kuota gratis Gemini.
