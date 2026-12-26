"""Fungsi pembersihan data yang dipakai bersama oleh notebook dan aplikasi Streamlit.
Dipisah ke modul sendiri agar pipeline .joblib bisa dimuat di mana saja (tidak bergantung pada __main__)."""
import re
import numpy as np
import pandas as pd

PLACEHOLDERS = {"?", "-", "tidak diisi", "", "nan", "none"}

# Fitur mentah yang dipakai model (setelah membuang id, kode_departemen_asal, tanggal_daftar, sudah_ajukan_resign)
NUM_RAW = ["indeks_pembangunan_kota", "jam_pelatihan", "skor_tes_awal", "jumlah_modul_selesai",
           "skor_kepuasan_kerja", "persentase_kenaikan_gaji", "jarak_rumah_ke_kantor_km",
           "estimasi_gaji_bulanan_juta", "lama_pengalaman_thn"]
CAT_RAW = ["kode_kota", "jenis_kelamin", "pengalaman_relevan", "status_kuliah", "pendidikan", "jurusan",
           "ukuran_perusahaan", "tipe_perusahaan", "jeda_pindah_kerja_thn", "sumber_info",
           "kegiatan_ekstrakurikuler", "akses_lamaran_linkedin", "sertifikasi_it"]
RAW_FEATURES = NUM_RAW + CAT_RAW

# Batas logis untuk nilai yang tidak wajar
RANGES = {"indeks_pembangunan_kota": (0, 1), "jam_pelatihan": (0, 1000), "skor_tes_awal": (0, 100),
          "skor_kepuasan_kerja": (0, 100), "persentase_kenaikan_gaji": (0, 100),
          "estimasi_gaji_bulanan_juta": (0.0001, 1000)}


def _parse_experience(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s == "<1":
        return 0.5
    if s == ">20":
        return 21.0
    m = re.match(r"^(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def _norm_cat(v):
    if pd.isna(v):
        return "tidak diketahui"
    s = str(v).strip().lower()
    if s in PLACEHOLDERS:
        return "tidak diketahui"
    if s == "oct-49":          # '10-49' yang berubah menjadi tanggal saat dibuka di Excel
        return "10-49"
    return s


def clean_features(X):
    """Terima DataFrame mentah, kembalikan DataFrame fitur bersih (NUM + CAT). Tanpa statistik yang dipelajari
    dari data, sehingga aman dipakai sebelum train-test split maupun di dalam Pipeline."""
    X = pd.DataFrame(X).copy()
    out = pd.DataFrame(index=X.index)
    for c in NUM_RAW:
        if c == "lama_pengalaman_thn":
            out[c] = X[c].map(_parse_experience)
        else:
            out[c] = pd.to_numeric(X[c], errors="coerce")
            if c in RANGES:
                lo, hi = RANGES[c]
                out[c] = out[c].where((out[c] >= lo) & (out[c] <= hi))
    for c in CAT_RAW:
        out[c] = X[c].map(_norm_cat)
    return out[NUM_RAW + CAT_RAW]


# ---------------------------------------------------------------------------
# Feature engineering (skenario tambahan "4-FeatureEng"). Hanya memakai kolom yang sah (tanpa sudah_ajukan_resign).
# ---------------------------------------------------------------------------
UKURAN_ORD = {"<10": 0, "10-49": 1, "50-99": 2, "100-500": 3, "500-999": 4,
              "1000-4999": 5, "5000-9999": 6, "10000+": 7}
SPLINE_COLS = ["skor_kepuasan_kerja", "persentase_kenaikan_gaji", "estimasi_gaji_bulanan_juta", "indeks_pembangunan_kota"]


def add_features(c):
    """Terima keluaran clean_features, tambahkan fitur turunan."""
    d = c.copy()
    d["hilang_tipe_perusahaan"] = (d.tipe_perusahaan == "tidak diketahui").astype(int)
    d["hilang_ukuran_perusahaan"] = (d.ukuran_perusahaan == "tidak diketahui").astype(int)
    d["jumlah_nilai_hilang"] = d[NUM_RAW].isna().sum(axis=1)
    d["ukuran_ordinal"] = d.ukuran_perusahaan.map(UKURAN_ORD)
    d["kenaikan_gaji_juta"] = d.estimasi_gaji_bulanan_juta * d.persentase_kenaikan_gaji / 100
    d["gaji_per_pengalaman"] = d.estimasi_gaji_bulanan_juta / (d.lama_pengalaman_thn + 1)
    d["kepuasan_x_kenaikan"] = d.skor_kepuasan_kerja * d.persentase_kenaikan_gaji / 100
    d["kepuasan_rendah"] = (d.skor_kepuasan_kerja < 50).astype(int)
    d["kenaikan_kecil"] = (d.persentase_kenaikan_gaji < 5).astype(int)
    d["linkedin_sering"] = (d.akses_lamaran_linkedin == "sering").astype(int)
    d["linkedin_x_ketidakpuasan"] = d.linkedin_sering * (100 - d.skor_kepuasan_kerja) / 100
    d["skor_risiko"] = d.kepuasan_rendah + d.kenaikan_kecil + d.linkedin_sering
    return d
