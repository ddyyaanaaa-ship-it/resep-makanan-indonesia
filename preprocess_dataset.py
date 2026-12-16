import csv
import io
import re
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_CSV = BASE_DIR / "resep_bersih.csv"

EXPECTED_COLUMNS = ["Title", "Ingredients", "Steps", "Loves", "URL"]


def baca_teks_mentah(file_path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return file_path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return file_path.read_text(encoding="utf-8", errors="replace")


def bersihkan_teks(teks: str) -> str:
    if not teks:
        return ""
    teks = str(teks)
    # Perbaiki artefak encoding umum
    replacements = {
        "Â¹/â": "1/2",
        "\ufeff": "",
        "\r\n": "\n",
        "\r": "\n",
    }
    for lama, baru in replacements.items():
        teks = teks.replace(lama, baru)

    # Hapus karakter kontrol aneh kecuali newline
    teks = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", teks)
    # Rapikan pemisah '--' menjadi baris/spasi bersih
    teks = re.sub(r"\s*--\s*", "\n", teks)
    # Rapikan spasi berlebih pada tiap baris
    baris_bersih = [re.sub(r"[ \t]+", " ", b).strip() for b in teks.split("\n")]
    baris_bersih = [b for b in baris_bersih if b]
    return "\n".join(baris_bersih).strip()


def parse_csv_resep(file_path: Path, sumber_bahan: str) -> list[dict]:
    mentah = baca_teks_mentah(file_path)
    baris_list = mentah.splitlines()
    if not baris_list:
        return []

    # Jika semua kolom masih menyatu dalam satu string per baris (seperti tampilan CSV terbungkus)
    rows_out = []
    reader = csv.reader(io.StringIO(mentah))
    parsed_rows = list(reader)

    if not parsed_rows:
        return []

    header = [h.strip() for h in parsed_rows[0]]
    is_single_col_header = (len(header) == 1 and "Title,Ingredients" in header[0])

    for idx, row in enumerate(parsed_rows[1:], start=2):
        if not row or all(not c.strip() for c in row):
            continue

        if is_single_col_header and len(row) == 1:
            # Coba pisahkan berdasarkan pola akhir ...,Loves,URL bila memungkinkan
            line = row[0].strip()
            parts = line.rsplit(",", 2)
            if len(parts) == 3:
                kiri, loves, url = parts[0], parts[1].strip(), parts[2].strip()
                # Pisahkan Title dan sisanya pada koma pertama
                if "," in kiri:
                    title, sisa = kiri.split(",", 1)
                    ingredients, steps = sisa, ""
                    if "--" in sisa:
                        # Pisahkan bagian bahan dan langkah secara heuristik jika ada penanda 'Cara Membuat' / 'Langkah'
                        m = re.search(r"(?:--|\s)(?:Cara Membuat|Langkah(?:-langkah)?|Instruksi)\s*:?", sisa, re.IGNORECASE)
                        if m:
                            ingredients = sisa[: m.start()]
                            steps = sisa[m.start() :]
                    rows_out.append({
                        "sumber_bahan": sumber_bahan,
                        "judul": bersihkan_teks(title),
                        "bahan": bersihkan_teks(ingredients),
                        "langkah": bersihkan_teks(steps),
                        "loves": bersihkan_teks(loves),
                        "url": url,
                    })
                else:
                    rows_out.append({
                        "sumber_bahan": sumber_bahan,
                        "judul": bersihkan_teks(kiri),
                        "bahan": "",
                        "langkah": "",
                        "loves": bersihkan_teks(loves),
                        "url": url,
                    })
            else:
                rows_out.append({
                    "sumber_bahan": sumber_bahan,
                    "judul": bersihkan_teks(line),
                    "bahan": "",
                    "langkah": "",
                    "loves": "",
                    "url": "",
                })
        else:
            title = row[0] if len(row) > 0 else ""
            ingredients = row[1] if len(row) > 1 else ""
            steps = row[2] if len(row) > 2 else ""
            loves = row[3] if len(row) > 3 else ""
            url = row[4] if len(row) > 4 else ""
            rows_out.append({
                "sumber_bahan": sumber_bahan,
                "judul": bersihkan_teks(title),
                "bahan": bersihkan_teks(ingredients),
                "langkah": bersihkan_teks(steps),
                "loves": bersihkan_teks(loves),
                "url": str(url).strip(),
            })

    return rows_out


def main():
    if not DATA_DIR.exists():
        print(f"Folder {DATA_DIR} tidak ditemukan.")
        return

    csv_files = sorted(DATA_DIR.glob("dataset-*.csv"))
    if not csv_files:
        print("Tidak ada file dataset-*.csv di folder data/.")
        return

    semua_data = []
    for f in csv_files:
        bahan = f.stem.replace("dataset-", "").strip()
        hasil = parse_csv_resep(f, bahan)
        print(f"{f.name}: {len(hasil)} baris terbaca")
        semua_data.extend(hasil)

    df = pd.DataFrame(semua_data)
    df = df[df["judul"].str.len() > 0].copy()
    df = df.drop_duplicates(subset=["sumber_bahan", "judul", "bahan"]).reset_index(drop=True)
    df.insert(0, "id_dokumen", df.index + 1)
    df["dokumen_teks"] = (
        df["judul"] + " " + df["bahan"] + " " + df["langkah"]
    ).str.replace("\n", " ", regex=False).str.strip()

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print("\n--- Ringkasan Hasil ---")
    print(f"Total dokumen bersih: {len(df)}")
    print(df["sumber_bahan"].value_counts())
    print(f"Tersimpan di: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()