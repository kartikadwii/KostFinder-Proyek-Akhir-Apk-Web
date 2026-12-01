# 🏠 KosFinder — Asisten Riset & Pemantau Harga Kos Yogyakarta

**KosFinder** adalah platform analitik berbasis web dan bot Telegram yang mengubah data iklan kos mentah menjadi rekomendasi cerdas, prediksi harga sewa wajar, segmentasi kelas kos, serta pemantauan perubahan harga otomatis di 14 Kemantren Kota Yogyakarta.

## ✨ Fitur Utama

1. **Prediksi Harga Sewa Wajar (Supervised ML — Regresi):**
   Menghitung estimasi harga pasar berdasarkan lokasi kemantren, jenis kos, luas kamar, dan fasilitas (AC, kamar mandi dalam, WiFi, dll.) untuk mendeteksi kategori *Worth It*, *Wajar*, atau *Overpriced*.
2. **Segmentasi Kelas Kos Otomatis (Unsupervised ML — K-Means Clustering):**
   Mengelompokkan kos ke dalam klaster **Ekonomis**, **Menengah**, dan **Eksklusif** secara objektif beserta visualisasi peta spasial interaktif.
3. **Analisis Sentimen Ulasan:**
   Mengevaluasi sentimen ulasan penghuni untuk membantu pengambilan keputusan sebelum menyewa.
4. **Otomatisasi End-to-End (CI/CD via GitHub Actions):**
   Menjalankan *crawling* data harian, deteksi kos baru/perubahan harga (`riwayat_perubahan_kos.csv`), *retraining* model ML, serta pengiriman laporan ke Telegram secara terjadwal setiap pagi pukul **07:15 WIB**.
5. **Asisten Interaktif & Laporan Excel (Web + Telegram Bot):**
   Mendukung perintah cepat `/ringkasan`, `/perubahan`, dan `/laporan` di Telegram serta ekspor laporan Excel multi-sheet langsung dari dashboard web.

---

## 🛠️ Arsitektur & Teknologi

* **Frontend & Dashboard:** Streamlit, PyDeck (Peta Spasial), Plotly/Matplotlib
* **Data Crawling:** Python, Playwright, Playwright-Stealth
* **Machine Learning:** Scikit-Learn, Pandas, NumPy, Joblib
* **Otomatisasi & Notifikasi:** GitHub Actions (Cron CI/CD), Telegram Bot API, OpenPyXL

---

## 📂 Struktur Direktori

```text
├── .github/workflows/
│   └── auto_crawl.yml          # Pipeline otomatisasi crawling, alert Telegram & retrain ML
├── models/                     # Model ML terlatih (Regresi & K-Means)
├── screenshot/                 # Dokumentasi tampilan dashboard aplikasi
├── app.py                      # Aplikasi utama dashboard web Streamlit
├── crawl_jogja.py              # Skrip web scraping data kos 14 Kemantren Yogyakarta
├── train_models.py             # Skrip pelatihan ulang model ML
├── telegram_bot.py             # Bot Telegram interaktif (/ringkasan, /perubahan, /laporan)
├── Sentimen_Ulasan.py          # Modul analisis sentimen ulasan
├── dataset_kos_yogyakarta.csv  # Dataset utama hasil crawling
├── riwayat_perubahan_kos.csv   # Log deteksi kos baru dan perubahan harga harian
└── requirements.txt            # Daftar dependensi Python