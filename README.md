# Sistem Temu Kembali Informasi Resep Makanan Indonesia

Aplikasi pencarian resep masakan Indonesia berbasis **Information Retrieval (IR)** menggunakan **Vector Space Model (TF-IDF)** dan **Cosine Similarity**, dilengkapi antarmuka web **Flask**, *stemming* bahasa Indonesia (**Sastrawi**), *caching* indeks lokal, serta skrip evaluasi **Precision@5**.

## Struktur Proyek

* `app.py` — Aplikasi web Flask (pencarian, filter kategori bahan, *top-k*, token terproses, *matched terms*, dan waktu eksekusi *query*).
* `ir_engine.py` — Mesin inti IR (*preprocessing*, *stemming* Sastrawi, pembangunan indeks TF-IDF, *cache*, dan pencarian *cosine similarity*).
* `evaluasi_ir.py` — Skrip evaluasi otomatis metrik **Precision@5** dan perbandingan *dengan stemming* vs *tanpa stemming*.
* `preprocess_dataset.py` — Skrip persiapan/pembersihan dataset resep.
* `resep_bersih.csv` & `data/` — Dataset resep yang digunakan sistem.
* `templates/index.html` — Tampilan antarmuka web pencarian resep.
* `.gitignore` — Mengabaikan folder lokal seperti `.venv/` dan `cache_ir/`.

## Cara Menjalankan Proyek

1. **Clone repository**
   ```bash
   git clone [https://github.com/ddyyaanaaa-ship-it/resep-makanan-indonesia.git](https://github.com/ddyyaanaaa-ship-it/resep-makanan-indonesia.git)
   cd resep-makanan-indonesia