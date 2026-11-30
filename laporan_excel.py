import io
import os
from datetime import datetime
import pandas as pd

FILE_DATASET = "dataset_kos_yogyakarta.csv"
FILE_PERUBAHAN = "riwayat_perubahan_kos.csv"


def buat_laporan_excel(df_kos: pd.DataFrame | None = None) -> bytes:
    """Menyusun laporan Excel multi-sheet (Data Kos, Statistik Harga, Ringkasan Analisis) dalam bentuk bytes."""
    if df_kos is None:
        df_kos = pd.read_csv(FILE_DATASET)

    # Sheet 2: Statistik Harga & Ketersediaan per Kemantren
    stat_kec = (
        df_kos.groupby("kecamatan", as_index=False)
        .agg(
            jumlah_unit=("nama_kos", "count"),
            kamar_siap_huni=("kamar_tersedia", "sum"),
            harga_minimum=("harga_bulanan", "min"),
            harga_rata_rata=("harga_bulanan", "mean"),
            harga_maksimum=("harga_bulanan", "max"),
            rata_rating=("rating", "mean"),
        )
        .sort_values("harga_rata_rata", ascending=True)
    )
    stat_kec["harga_rata_rata"] = stat_kec["harga_rata_rata"].round(0).astype(int)
    stat_kec["rata_rating"] = stat_kec["rata_rating"].round(2)

    # Sheet 3: Ringkasan Analisis (Metrik Utama, Distribusi Tipe, Top 5 Rating, & Perubahan Terbaru)
    is_sintetis = df_kos["nama_kos"].astype(str).str.contains("#", regex=False)
    ringkasan_metrik = pd.DataFrame([
        {"Indikator": "Waktu Pembuatan Laporan", "Nilai": datetime.now().strftime("%Y-%m-%d %H:%M:%S WIB")},
        {"Indikator": "Total Unit Kos Terdata", "Nilai": f"{len(df_kos)} unit"},
        {"Indikator": "Komposisi Data Asli vs Sintetis", "Nilai": f"{int((~is_sintetis).sum())} Asli | {int(is_sintetis.sum())} Sintetis"},
        {"Indikator": "Total Kamar Siap Huni", "Nilai": f"{int(df_kos['kamar_tersedia'].sum())} kamar"},
        {"Indikator": "Rata-rata Tarif Bulanan", "Nilai": f"Rp {df_kos['harga_bulanan'].mean():,.0f}"},
        {"Indikator": "Tarif Termurah", "Nilai": f"Rp {df_kos['harga_bulanan'].min():,.0f}"},
        {"Indikator": "Tarif Termahal", "Nilai": f"Rp {df_kos['harga_bulanan'].max():,.0f}"},
    ])

    distribusi_tipe = (
        df_kos.groupby("tipe_kos", as_index=False)
        .agg(jumlah_unit=("nama_kos", "count"), rata_harga=("harga_bulanan", "mean"))
    )
    distribusi_tipe["rata_harga"] = distribusi_tipe["rata_harga"].round(0).astype(int)

    top_rekomendasi = (
        df_kos[df_kos["kamar_tersedia"] > 0]
        .sort_values(by=["rating", "harga_bulanan"], ascending=[False, True])
        .head(5)[["nama_kos", "kecamatan", "tipe_kos", "harga_bulanan", "rating", "fasilitas"]]
    )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        # Sheet 1: Data Kos Lengkap
        df_kos.to_excel(writer, sheet_name="Data Kos", index=False)

        # Sheet 2: Statistik Harga per Kemantren
        stat_kec.to_excel(writer, sheet_name="Statistik Harga", index=False)

        # Sheet 3: Ringkasan Analisis
        ringkasan_metrik.to_excel(writer, sheet_name="Ringkasan Analisis", index=False, startrow=0)
        distribusi_tipe.to_excel(writer, sheet_name="Ringkasan Analisis", index=False, startrow=len(ringkasan_metrik) + 3)
        top_rekomendasi.to_excel(writer, sheet_name="Ringkasan Analisis", index=False, startrow=len(ringkasan_metrik) + len(distribusi_tipe) + 6)

        # Tambahkan tabel perubahan harga/kos baru di Sheet 3 jika file log tersedia
        if os.path.exists(FILE_PERUBAHAN):
            df_ubah = pd.read_csv(FILE_PERUBAHAN)
            if not df_ubah.empty:
                baris_mulai = len(ringkasan_metrik) + len(distribusi_tipe) + len(top_rekomendasi) + 9
                df_ubah.to_excel(writer, sheet_name="Ringkasan Analisis", index=False, startrow=baris_mulai)

        # Penyesuaian lebar kolom otomatis agar tidak terpotong saat dibuka di Excel
        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            for col in ws.columns:
                max_len = max((len(str(cell.value or "")) for cell in col), default=12)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 48)

    return buffer.getvalue()


if __name__ == "__main__":
    nama_file = "Laporan_KosFinder_Yogyakarta.xlsx"
    with open(nama_file, "wb") as f:
        f.write(buat_laporan_excel())
    print(f"Berhasil membuat {nama_file}")