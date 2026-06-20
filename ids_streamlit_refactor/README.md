# IDS Random Forest Streamlit Refactor

Struktur kode dibuat terpisah tanpa mengubah alur utama pipeline:

1. `src/config.py` untuk konfigurasi.
2. `src/ml_pipeline.py` untuk load data, cleaning, split, preprocessing, training, evaluasi, latency, save model, dan sanity check.
3. `src/ml_outputs.py` untuk confusion matrix, feature importance, grafik, CSV, PNG, dan output pendukung.
4. `app.py` untuk tampilan Streamlit.

## Jalankan lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Catatan upload ke Streamlit Cloud

Path Windows seperti `D:/...` tidak bisa dipakai di Streamlit Cloud. Gunakan salah satu cara:

1. Upload file `.parquet` lewat sidebar aplikasi; atau
2. Simpan dataset dalam folder `archive/` di repository.

Output otomatis dibuat ke folder `output/`, sedangkan model tersimpan ke folder `models/`.
