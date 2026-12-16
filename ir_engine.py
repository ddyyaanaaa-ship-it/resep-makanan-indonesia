import json
import pickle
import re
import time
from pathlib import Path
import pandas as pd
from scipy import sparse
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
DATA_BERSIH_CSV = BASE_DIR / "resep_bersih.csv"
CACHE_DIR = BASE_DIR / "cache_ir"
STEM_CACHE_FILE = CACHE_DIR / "stem_cache.json"
TFIDF_MATRIX_FILE = CACHE_DIR / "tfidf_matrix.npz"
VECTORIZER_FILE = CACHE_DIR / "vectorizer.pkl"
INDEKS_CSV_FILE = CACHE_DIR / "indeks_resep.csv"
INFO_JSON_FILE = CACHE_DIR / "info_indeks.json"

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "atau",
    "itu", "ini", "ada", "adalah", "sebagai", "oleh", "karena", "jika",
    "agar", "supaya", "maka", "pun", "lah", "kah", "nya", "ku", "mu",
    "saya", "aku", "kamu", "kita", "kami", "mereka", "ia", "dia",
    "secukupnya", "sesuai", "selera", "buah", "butir", "lembar", "batang",
    "siung", "ruas", "sdm", "sdt", "gr", "gram", "kg", "ml", "liter",
    "potong", "iris", "haluskan", "masukkan", "beri", "lalu", "kemudian",
    "setelah", "hingga", "sampai", "angkat", "sajikan"
}


class ResepIREngine:
    def __init__(self, csv_path: Path = DATA_BERSIH_CSV):
        self.csv_path = csv_path
        self.stemmer = StemmerFactory().create_stemmer()
        self._stem_cache: dict[str, str] = self._muat_stem_cache()
        self.df = pd.DataFrame()
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = None

    def _muat_stem_cache(self) -> dict[str, str]:
        if STEM_CACHE_FILE.exists():
            try:
                with open(STEM_CACHE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _simpan_stem_cache(self):
        CACHE_DIR.mkdir(exist_ok=True)
        with open(STEM_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(self._stem_cache, f, ensure_ascii=False)

    def _stem_token(self, token: str) -> str:
        if token not in self._stem_cache:
            self._stem_cache[token] = self.stemmer.stem(token)
        return self._stem_cache[token]

    def preprocess_teks(self, teks: str, gunakan_stemming: bool = True) -> str:
        if not teks or not isinstance(teks, str):
            return ""
        teks = teks.lower()
        teks = re.sub(r"[^a-z\s]", " ", teks)
        tokens = [
            t for t in teks.split()
            if len(t) > 1 and t not in STOPWORDS_ID
        ]
        if gunakan_stemming:
            tokens = [self._stem_token(t) for t in tokens]
        return " ".join(tokens)

    def bangun_indeks(self, gunakan_stemming: bool = True, simpan_cache: bool = True, paksa_bangun_ulang: bool = False):
        CACHE_DIR.mkdir(exist_ok=True)

        # Jika cache indeks sudah ada dan tidak dipaksa bangun ulang, muat langsung
        if (
            not paksa_bangun_ulang
            and INDEKS_CSV_FILE.exists()
            and TFIDF_MATRIX_FILE.exists()
            and VECTORIZER_FILE.exists()
        ):
            self.df = pd.read_csv(INDEKS_CSV_FILE).fillna("")
            self.tfidf_matrix = sparse.load_npz(TFIDF_MATRIX_FILE)
            with open(VECTORIZER_FILE, "rb") as f:
                self.vectorizer = pickle.load(f)
            print(f"Indeks dimuat dari cache ({len(self.df)} dokumen).")
            return

        if not self.csv_path.exists():
            raise FileNotFoundError(f"File {self.csv_path} tidak ditemukan. Jalankan preprocess_dataset.py dulu.")

        t0 = time.perf_counter()
        self.df = pd.read_csv(self.csv_path).fillna("")
        total = len(self.df)
        hasil_teks = []

        # Kumpulkan dulu token unik seluruh korpus agar Sastrawi hanya memproses kata unik sekali
        kumpulan_token_unik = set()
        token_per_dokumen = []
        for raw in self.df["dokumen_teks"]:
            teks_lower = re.sub(r"[^a-z\s]", " ", str(raw).lower())
            toks = [t for t in teks_lower.split() if len(t) > 1 and t not in STOPWORDS_ID]
            token_per_dokumen.append(toks)
            if gunakan_stemming:
                kumpulan_token_unik.update(toks)

        if gunakan_stemming:
            belum_di_stem = [t for t in kumpulan_token_unik if t not in self._stem_cache]
            print(f"Total token unik: {len(kumpulan_token_unik)} | Perlu di-stem baru: {len(belum_di_stem)}")
            for idx, tok in enumerate(belum_di_stem, start=1):
                self._stem_cache[tok] = self.stemmer.stem(tok)
                if idx % 2000 == 0 or idx == len(belum_di_stem):
                    print(f"  Stemming kosakata unik: {idx}/{len(belum_di_stem)} ({time.perf_counter() - t0:.1f}s)")
                    if simpan_cache:
                        self._simpan_stem_cache()

            for i, toks in enumerate(token_per_dokumen, start=1):
                hasil_teks.append(" ".join(self._stem_cache[t] for t in toks))
                if i % 4000 == 0 or i == total:
                    print(f"  Menyusun teks terindeks: {i}/{total}")
        else:
            hasil_teks = [" ".join(toks) for toks in token_per_dokumen]

        self.df["teks_indeks"] = hasil_teks
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["teks_indeks"])

        if simpan_cache:
            self._simpan_stem_cache()
            self.df[["id_dokumen", "sumber_bahan", "judul", "bahan", "langkah", "loves", "url", "teks_indeks"]].to_csv(
                INDEKS_CSV_FILE, index=False, encoding="utf-8-sig"
            )
            sparse.save_npz(TFIDF_MATRIX_FILE, self.tfidf_matrix)
            with open(VECTORIZER_FILE, "wb") as f:
                pickle.dump(self.vectorizer, f)
            with open(INFO_JSON_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "jumlah_dokumen": len(self.df),
                    "jumlah_fitur_vocab": len(self.vectorizer.vocabulary_),
                    "gunakan_stemming": gunakan_stemming,
                    "waktu_detik": round(time.perf_counter() - t0, 2),
                }, f, indent=2)

        print(f"Selesai dalam {time.perf_counter() - t0:.1f} detik.")

    def cari(self, query: str, kategori_bahan: str = "", top_k: int = 10) -> list[dict]:
        if self.tfidf_matrix is None or self.df.empty:
            self.bangun_indeks()

        query_bersih = self.preprocess_teks(query, gunakan_stemming=True)
        if not query_bersih.strip():
            return []

        vec_query = self.vectorizer.transform([query_bersih])
        skor_kemiripan = cosine_similarity(vec_query, self.tfidf_matrix).flatten()

        df_hasil = self.df.copy()
        df_hasil["skor_similarity"] = skor_kemiripan

        if kategori_bahan and kategori_bahan.lower() != "semua":
            df_hasil = df_hasil[df_hasil["sumber_bahan"].str.lower() == kategori_bahan.lower()]

        df_hasil = df_hasil[df_hasil["skor_similarity"] > 0].sort_values(
            by="skor_similarity", ascending=False
        ).head(top_k)

        hasil = []
        for peringkat, (_, row) in enumerate(df_hasil.iterrows(), start=1):
            hasil.append({
                "peringkat": peringkat,
                "id_dokumen": int(row["id_dokumen"]),
                "sumber_bahan": row["sumber_bahan"],
                "judul": row["judul"],
                "bahan": row["bahan"],
                "langkah": row["langkah"],
                "url": row["url"],
                "skor": round(float(row["skor_similarity"]), 4),
            })
    def cari_detail(self, query: str, kategori_bahan: str = "", top_k: int = 10) -> dict:
        t_mulai = time.perf_counter()
        if self.tfidf_matrix is None or self.df.empty:
            self.bangun_indeks()

        query_bersih = self.preprocess_teks(query, gunakan_stemming=True)
        token_query = query_bersih.split()
        if not token_query:
            return {
                "hasil": [],
                "query_bersih": "",
                "token_query": [],
                "waktu_ms": round((time.perf_counter() - t_mulai) * 1000, 2),
            }

        vec_query = self.vectorizer.transform([query_bersih])
        skor_kemiripan = cosine_similarity(vec_query, self.tfidf_matrix).flatten()

        df_hasil = self.df.copy()
        df_hasil["skor_similarity"] = skor_kemiripan

        if kategori_bahan and kategori_bahan.lower() != "semua":
            df_hasil = df_hasil[df_hasil["sumber_bahan"].str.lower() == kategori_bahan.lower()]

        df_hasil = df_hasil[df_hasil["skor_similarity"] > 0].sort_values(
            by="skor_similarity", ascending=False
        ).head(top_k)

        set_query = set(token_query)
        hasil = []
        for peringkat, (_, row) in enumerate(df_hasil.iterrows(), start=1):
            set_dok = set(str(row.get("teks_indeks", "")).split())
            cocok = sorted(set_query.intersection(set_dok))
            hasil.append({
                "peringkat": peringkat,
                "id_dokumen": int(row["id_dokumen"]),
                "sumber_bahan": row["sumber_bahan"],
                "judul": row["judul"],
                "bahan": row["bahan"],
                "langkah": row["langkah"],
                "url": row["url"],
                "skor": round(float(row["skor_similarity"]), 4),
                "matched_terms": cocok,
            })

        return {
            "hasil": hasil,
            "query_bersih": query_bersih,
            "token_query": token_query,
            "waktu_ms": round((time.perf_counter() - t_mulai) * 1000, 2),
        }
        return hasil


if __name__ == "__main__":
    engine = ResepIREngine()
    print("Membangun indeks TF-IDF...")
    engine.bangun_indeks(gunakan_stemming=True, simpan_cache=True)
    print(f"Indeks selesai! Jumlah fitur kosakata: {len(engine.vectorizer.vocabulary_)}")

    contoh_query = "ayam suwir pedas kemangi"
    print(f"\nHasil pencarian untuk query: '{contoh_query}'")
    for item in engine.cari(contoh_query, top_k=5):
        print(f"#{item['peringkat']} [{item['sumber_bahan']}] {item['judul']} (skor: {item['skor']})")