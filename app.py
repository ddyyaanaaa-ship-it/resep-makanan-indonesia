from flask import Flask, render_template, request
from ir_engine import ResepIREngine

app = Flask(__name__)

engine = ResepIREngine()
engine.bangun_indeks(gunakan_stemming=True, simpan_cache=True)

KATEGORI_LIST = [
    "semua",
    "ayam",
    "ikan",
    "kambing",
    "sapi",
    "tahu",
    "telur",
    "tempe",
    "udang",
]


@app.route("/", methods=["GET"])
def index():
    query = request.args.get("q", "").strip()
    kategori = request.args.get("kategori", "semua").strip().lower()
    if kategori not in KATEGORI_LIST:
        kategori = "semua"

    try:
        top_k = int(request.args.get("top_k", 10))
        top_k = max(1, min(top_k, 50))
    except ValueError:
        top_k = 10

    info_vocab = len(engine.vectorizer.vocabulary_) if getattr(engine.vectorizer, "vocabulary_", None) else 0

    if query:
        detail = engine.cari_detail(query, kategori_bahan=kategori, top_k=top_k)
        hasil = detail["hasil"]
        token_query = detail["token_query"]
        waktu_ms = detail["waktu_ms"]
    else:
        hasil = []
        token_query = []
        waktu_ms = 0.0

    return render_template(
        "index.html",
        query=query,
        kategori=kategori,
        top_k=top_k,
        kategori_list=KATEGORI_LIST,
        hasil=hasil,
        token_query=token_query,
        waktu_ms=waktu_ms,
        total_dokumen=len(engine.df),
        total_vocab=info_vocab,
    )


if __name__ == "__main__":
    app.run(debug=True)