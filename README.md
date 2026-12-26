# UAS Bengkel Koding — Prediksi Keinginan Pindah Kerja

Klasifikasi biner `ingin_pindah_kerja` pada 25.000 peserta pelatihan, 9 model (3 kategori × 3 skenario), dan deployment Streamlit.

## Isi
| File | Fungsi |
|---|---|
| `UAS_Bengkod_Prediksi_Pindah_Kerja.ipynb` | EDA, Direct, Preprocessing, Tuning, perbandingan, simpan model |
| `preprocessing_utils.py` | Fungsi pembersihan data (dipakai notebook & app) |
| `app.py` | Aplikasi Streamlit |
| `model_terbaik.joblib`, `metadata.json`, `feature_importance.csv`, `hasil_perbandingan_model.csv` | Artefak model |
| `requirements.txt` | Dependensi Streamlit Cloud |
| `UAS_DS_BENGKOD.csv` | Dataset |

## Hasil ringkas (data uji)
| Model | Direct | Preprocessing | Tuning |
|---|---|---|---|
| Logistic Regression | F1 0,563 | F1 0,697 | F1 0,697 |
| Random Forest | F1 0,880* | F1 0,681 | **F1 0,725** |
| Voting (LR+KNN+DT) | F1 0,691 | F1 0,703 | F1 0,708 |

\* Skor Direct digelembungkan: memakai `sudah_ajukan_resign` (leakage) dan ±36% baris uji punya salinan identik di data latih.
**Model terbaik: Random Forest hasil tuning** (acc 0,859 · precision 0,705 · recall 0,747 · F1 0,725).

## Menjalankan lokal
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Cloud
1. Buat repositori GitHub, unggah seluruh isi folder ini.
2. Buka share.streamlit.io, pilih **New app**, pilih repositori, branch, dan file utama `app.py`.
3. Klik **Deploy**. Pastikan versi `scikit-learn` di `requirements.txt` sama dengan versi saat model disimpan (1.9.1); jika Streamlit Cloud tidak menyediakannya, jalankan ulang notebook dengan versi yang tersedia.
