from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ir_engine import ResepIREngine

KUERI_UJI = [
    ("ayam suwir pedas kemangi", ["ayam", "suwir", "pedas", "kemangi"]),
    ("rendang daging sapi santan", ["rendang", "daging", "sapi", "santan"]),
    ("orek tempe manis kecap", ["orek", "tempe", "manis", "kecap"]),
    ("gulai kambing berempah", ["gulai", "kambing", "rempah"]),
    ("udang balado pete", ["udang", "balado", "pete"]),
]


def precision_at_k(hasil_items: list[dict], kata_kunci_relevan: list[str], k: int = 5) -> float:
    top_items = hasil_items[:k]
    if not top_items:
        return 0.0
    relevan = 0
    for item in top_items:
        teks_cek = f"{item['judul']} {item['bahan']}".lower()
        if any(kata in teks_cek for kata in kata_kunci_relevan):
            relevan += 1
    return round(relevan / len(top_items), 4)


def jalankan_evaluasi():
    engine = ResepIREngine()
    engine.bangun_indeks(gunakan_stemming=True, simpan_cache=True)

    # Susun teks mentah dari judul, bahan, dan langkah agar aman saat dimuat dari cache
    teks_mentah = (
        engine.df.get("judul", "").astype(str)
        + " "
        + engine.df.get("bahan", "").astype(str)
        + " "
        + engine.df.get("langkah", "").astype(str)
    )

    teks_tanpa_stem = [
        engine.preprocess_teks(raw, gunakan_stemming=False)
        for raw in teks_mentah
    ]
    vec_no_stem = TfidfVectorizer()
    mat_no_stem = vec_no_stem.fit_transform(teks_tanpa_stem)

    print("=== EVALUASI P@5: DENGAN STEMMING VS TANPA STEMMING ===")
    skor_stem_all = []
    skor_nostem_all = []

    for query, kunci in KUERI_UJI:
        res_stem = engine.cari_detail(query, top_k=5)["hasil"]
        p5_stem = precision_at_k(res_stem, kunci, k=5)
        skor_stem_all.append(p5_stem)

        q_nostem = engine.preprocess_teks(query, gunakan_stemming=False)
        sim_nostem = cosine_similarity(vec_no_stem.transform([q_nostem]), mat_no_stem).flatten()
        idx_top = sim_nostem.argsort()[::-1][:5]
        res_nostem = [
            {
                "judul": engine.df.iloc[i]["judul"],
                "bahan": engine.df.iloc[i]["bahan"],
            }
            for i in idx_top if sim_nostem[i] > 0
        ]
        p5_nostem = precision_at_k(res_nostem, kunci, k=5)
        skor_nostem_all.append(p5_nostem)

        print(f"Query: '{query}' -> P@5 (Stemming): {p5_stem:.2f} | P@5 (Tanpa Stemming): {p5_nostem:.2f}")

    rata_stem = sum(skor_stem_all) / len(skor_stem_all)
    rata_nostem = sum(skor_nostem_all) / len(skor_nostem_all)
    print(f"\nRata-rata P@5 (Dengan Stemming): {rata_stem:.4f}")
    print(f"Rata-rata P@5 (Tanpa Stemming): {rata_nostem:.4f}")


if __name__ == "__main__":
    jalankan_evaluasi()