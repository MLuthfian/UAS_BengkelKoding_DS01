import json
import os
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import preprocessing_utils as U

st.set_page_config(
    page_title="CareerPulse · Prediksi Keinginan Pindah Kerja",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(html: str):
    """Render HTML without leading-space indentation so CommonMark never treats it as a code block."""
    clean = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


@st.cache_resource
def load():
    model = joblib.load("model_terbaik.joblib")
    with open("metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    imp = pd.read_csv("feature_importance.csv")
    res_path = (
        "hasil_feature_engineering.csv"
        if os.path.exists("hasil_feature_engineering.csv")
        else "hasil_perbandingan_model.csv"
    )
    res = pd.read_csv(res_path)
    return model, meta, imp, res


model, meta, imp, res = load()

LABEL = {
    "indeks_pembangunan_kota": "Indeks pembangunan kota (0–1)",
    "jam_pelatihan": "Jam pelatihan",
    "skor_tes_awal": "Skor tes awal (0–100)",
    "jumlah_modul_selesai": "Jumlah modul selesai",
    "skor_kepuasan_kerja": "Skor kepuasan kerja",
    "persentase_kenaikan_gaji": "Kenaikan gaji (%)",
    "jarak_rumah_ke_kantor_km": "Jarak rumah ke kantor (km)",
    "estimasi_gaji_bulanan_juta": "Estimasi gaji bulanan (juta Rp)",
    "lama_pengalaman_thn": "Lama pengalaman (tahun)",
    "kode_kota": "Kode kota",
    "jenis_kelamin": "Jenis kelamin",
    "pengalaman_relevan": "Pengalaman relevan",
    "status_kuliah": "Status kuliah",
    "pendidikan": "Pendidikan",
    "jurusan": "Jurusan",
    "ukuran_perusahaan": "Ukuran perusahaan",
    "tipe_perusahaan": "Tipe perusahaan",
    "jeda_pindah_kerja_thn": "Jeda pindah kerja (tahun)",
    "sumber_info": "Sumber info program",
    "kegiatan_ekstrakurikuler": "Kegiatan ekstrakurikuler",
    "akses_lamaran_linkedin": "Akses lamaran di LinkedIn",
    "sertifikasi_it": "Sertifikasi IT",
}

SHORT_LABEL = {
    "skor_kepuasan_kerja": "Kepuasan Kerja",
    "persentase_kenaikan_gaji": "Kenaikan Gaji",
    "estimasi_gaji_bulanan_juta": "Estimasi Gaji",
    "akses_lamaran_linkedin": "Akses LinkedIn",
    "indeks_pembangunan_kota": "Indeks Kota",
    "kode_kota": "Kode Kota",
    "lama_pengalaman_thn": "Pengalaman",
    "jam_pelatihan": "Jam Pelatihan",
    "jarak_rumah_ke_kantor_km": "Jarak Kantor",
    "ukuran_perusahaan": "Ukuran Prsh.",
    "tipe_perusahaan": "Tipe Prsh.",
    "pendidikan": "Pendidikan",
}

HELP = {
    "skor_kepuasan_kerja": "Semakin rendah, semakin besar kecenderungan ingin pindah.",
    "persentase_kenaikan_gaji": "Kenaikan gaji kecil cenderung meningkatkan keinginan pindah.",
    "akses_lamaran_linkedin": "Seberapa sering peserta membuka lowongan di LinkedIn.",
    "jeda_pindah_kerja_thn": "Selisih tahun antara pekerjaan sebelumnya dan sekarang.",
}

# ---------------------------------------------------------------------------
# Global Dark Bento CSS (FinPoint-inspired)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-main: #0D0D0F;
    --bg-card: #161619;
    --bg-subcard: #1F1F23;
    --border-subtle: #27272C;
    --accent-orange: #F0441A;
    --accent-green: #6EE7A0;
    --accent-yellow: #FACC15;
    --text-primary: #F4F4F5;
    --text-muted: #9CA3AF;
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: var(--bg-main) !important;
    color: var(--text-primary) !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0.5rem !important;
}
#MainMenu, footer { visibility: hidden; }

.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1320px !important;
}

/* Top Navbar Pill Buttons */
div[data-testid="stHorizontalBlock"].nav-row {
    background: #141417;
    border: 1px solid #26262B;
    border-radius: 18px;
    padding: 8px 16px;
    margin-bottom: 18px;
    align-items: center;
}

.stButton > button {
    border-radius: 999px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.42rem 1.05rem !important;
    transition: all 0.2s ease !important;
}

.stButton > button[kind="secondary"] {
    background-color: transparent !important;
    color: #9CA3AF !important;
    border: 1px solid transparent !important;
}
.stButton > button[kind="secondary"]:hover {
    color: #FFFFFF !important;
    background-color: #232328 !important;
}

.stButton > button[kind="primary"] {
    background-color: #FFFFFF !important;
    color: #0D0D0F !important;
    border: 1px solid #FFFFFF !important;
}

/* Form Submit Button */
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #F0441A 0%, #D93812 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.65rem 1.6rem !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    width: 100% !important;
    box-shadow: 0 6px 20px rgba(240, 68, 26, 0.3) !important;
}
div[data-testid="stFormSubmitButton"] > button:hover {
    filter: brightness(1.08);
    transform: translateY(-1px);
}

/* Bento Cards */
.bento-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 20px;
    padding: 20px 22px;
    margin-bottom: 16px;
}

.bento-subcard {
    background: var(--bg-subcard);
    border: 1px solid #2A2A30;
    border-radius: 14px;
    padding: 14px 16px;
}

.hero-orange {
    background: linear-gradient(145deg, #F24B22 0%, #DF3A12 100%);
    border-radius: 18px;
    padding: 20px 22px 14px 22px;
    color: #FFFFFF;
    position: relative;
    overflow: hidden;
    box-shadow: 0 12px 32px rgba(240, 68, 26, 0.22);
}

.pill-badge-green {
    display: inline-block;
    background: #6EE7A0;
    color: #062815;
    font-weight: 700;
    font-size: 0.78rem;
    padding: 3px 10px;
    border-radius: 999px;
    vertical-align: middle;
}

.pill-badge-red {
    display: inline-block;
    background: #FCA5A5;
    color: #450A0A;
    font-weight: 700;
    font-size: 0.78rem;
    padding: 3px 10px;
    border-radius: 999px;
    vertical-align: middle;
}

.pill-badge-white {
    display: inline-block;
    background: #FFFFFF;
    color: #18181B;
    font-weight: 700;
    font-size: 0.78rem;
    padding: 4px 11px;
    border-radius: 999px;
    vertical-align: middle;
}

.bar-label {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 0.78rem;
    color: #A1A1AA;
    margin-bottom: 6px;
}

.tick-green { width: 3px; height: 12px; border-radius: 2px; background: #6EE7A0; display: inline-block; }
.tick-orange { width: 3px; height: 12px; border-radius: 2px; background: #F0441A; display: inline-block; }
.tick-yellow { width: 3px; height: 12px; border-radius: 2px; background: #FACC15; display: inline-block; }

/* Inputs dark styling */
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] > div > div {
    background-color: #1F1F23 !important;
    color: #F4F4F5 !important;
    border-color: #2E2E35 !important;
    border-radius: 10px !important;
}

div[data-testid="stForm"] {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 20px;
    padding: 20px 22px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: var(--bg-subcard);
    border: 1px solid #2A2A30;
    border-radius: 14px;
    padding: 14px 16px;
}
div[data-testid="stMetricLabel"] { color: #9CA3AF !important; }
div[data-testid="stMetricValue"] { color: #FFFFFF !important; font-weight: 700 !important; }
</style>
""",
    unsafe_allow_html=True,
)


def default_input():
    vals = {}
    for c in U.NUM_RAW:
        m = meta["num"][c]
        vals[c] = int(m["median"]) if c == "jumlah_modul_selesai" else float(round(m["median"], 3))
    for c in U.CAT_RAW:
        opts = meta["cat"][c]
        vals[c] = (
            "tidak diketahui"
            if "tidak diketahui" in opts and c not in ("pengalaman_relevan",)
            else opts[0]
        )
    return vals


if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Prediksi"
if "vals" not in st.session_state:
    st.session_state.vals = default_input()


def predict_profile(vals):
    X = pd.DataFrame([vals])[U.RAW_FEATURES]
    p = float(model.predict_proba(X)[0, 1])
    pred = int(model.predict(X)[0])
    return p, pred


def build_satisfaction_curve_svg(vals, current_p):
    """Simulasikan probabilitas pindah kerja saat skor kepuasan kerja berubah 30..90."""
    xs = [30, 40, 50, 60, 70, 80, 90]
    sim_rows = []
    for x in xs:
        r = dict(vals)
        r["skor_kepuasan_kerja"] = float(x)
        sim_rows.append(r)
    probs = model.predict_proba(pd.DataFrame(sim_rows)[U.RAW_FEATURES])[:, 1]

    w, h = 520, 165
    pad_l, pad_r, pad_t, pad_b = 34, 18, 20, 26
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    pts = []
    for i, pr in enumerate(probs):
        cx = pad_l + (i / (len(xs) - 1)) * pw
        cy = pad_t + (1.0 - min(max(float(pr), 0.0), 1.0)) * ph
        pts.append((cx, cy, xs[i], float(pr)))

    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
    area_pts = f"{pts[0][0]:.1f},{h - pad_b} " + poly_pts + f" {pts[-1][0]:.1f},{h - pad_b}"

    cur_sat = min(max(float(vals["skor_kepuasan_kerja"]), 30.0), 90.0)
    cur_x = pad_l + ((cur_sat - 30.0) / 60.0) * pw
    cur_y = pad_t + (1.0 - min(max(current_p, 0.0), 1.0)) * ph

    labels_svg = "".join(
        f'<text x="{x:.1f}" y="{h - 6}" fill="rgba(255,255,255,0.75)" font-size="10" text-anchor="middle">{lbl}</text>'
        for x, _, lbl, _ in pts
    )

    p_low = probs[0]
    p_high = probs[-1]
    diff_pct = (p_high - p_low) * 100

    return f"""
    <svg viewBox="0 0 {w} {h}" width="100%" height="175" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <pattern id="diagHatch" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
          <line x1="0" y1="0" x2="0" y2="6" stroke="rgba(255,255,255,0.22)" stroke-width="2" />
        </pattern>
      </defs>
      <text x="4" y="{pad_t + 6}" fill="rgba(255,255,255,0.7)" font-size="10">100%</text>
      <text x="4" y="{pad_t + ph * 0.5 + 4}" fill="rgba(255,255,255,0.7)" font-size="10">50%</text>
      <line x1="{pad_l}" y1="{pad_t + ph * 0.5}" x2="{w - pad_r}" y2="{pad_t + ph * 0.5}" stroke="rgba(255,255,255,0.16)" stroke-dasharray="4 4"/>
      <polygon points="{area_pts}" fill="url(#diagHatch)" />
      <polyline points="{poly_pts}" fill="none" stroke="#FDE047" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />
      <line x1="{cur_x:.1f}" y1="{pad_t}" x2="{cur_x:.1f}" y2="{h - pad_b}" stroke="rgba(255,255,255,0.55)" stroke-width="1.5" stroke-dasharray="3 3" />
      <circle cx="{cur_x:.1f}" cy="{cur_y:.1f}" r="5.5" fill="#FFFFFF" stroke="#18181B" stroke-width="2" />
      <g transform="translate({min(cur_x + 12, w - 155):.1f}, 18)">
        <rect width="142" height="58" rx="10" fill="#161619" stroke="rgba(255,255,255,0.15)" />
        <text x="10" y="18" fill="#A1A1AA" font-size="9.5">Kepuasan 30 → 90</text>
        <text x="10" y="34" fill="#FFFFFF" font-size="11" font-weight="700">{p_low:.0%} → {p_high:.0%}</text>
        <text x="10" y="49" fill="#6EE7A0" font-size="9.5" font-weight="600">Δ {diff_pct:+.1f} poin risiko</text>
      </g>
      {labels_svg}
    </svg>
    """


def build_risk_gauge_svg(risk_score):
    """Semi-circular risk gauge SVG (0-100) matching the Risk Score card."""
    import math

    pct = min(max(risk_score / 100.0, 0.0), 1.0)
    cx, cy, r = 110, 105, 76
    angle = math.pi * (1.0 - pct)
    ex = cx + r * math.cos(angle)
    ey = cy - r * math.sin(angle)
    arc_color = "#6EE7A0" if risk_score < 50 else "#F0441A"

    return f"""
    <svg viewBox="0 0 220 122" width="100%" height="128" xmlns="http://www.w3.org/2000/svg">
      <path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="#27272C" stroke-width="18" stroke-linecap="round" />
      <path d="M {cx - r} {cy} A {r} {r} 0 0 1 {ex:.1f} {ey:.1f}" fill="none" stroke="{arc_color}" stroke-width="18" stroke-linecap="round" />
      <circle cx="{ex:.1f}" cy="{ey:.1f}" r="7" fill="#FFFFFF" stroke="{arc_color}" stroke-width="3" />
    </svg>
    """


# ---------------------------------------------------------------------------
# Top Navigation Bar
# ---------------------------------------------------------------------------
nav_l, nav_c1, nav_c2, nav_c3, nav_r = st.columns([2.2, 1.1, 1.3, 1.3, 2.1])
with nav_l:
    st.markdown(
        f"""
<div style="display:flex;align-items:center;gap:10px;padding:6px 0;">
<div style="width:32px;height:32px;border-radius:10px;background:linear-gradient(135deg,#6EE7A0,#10B981);display:flex;align-items:center;justify-content:center;font-weight:800;color:#062815;">🧭</div>
<div>
<div style="font-weight:800;font-size:1.05rem;letter-spacing:-0.02em;color:#FFFFFF;">CareerPulse</div>
<div style="font-size:0.72rem;color:#9CA3AF;">UAS Bengkod DS01</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

with nav_c1:
    if st.button("Prediksi", type="primary" if st.session_state.active_tab == "Prediksi" else "secondary", width="stretch"):
        st.session_state.active_tab = "Prediksi"
        st.rerun()
with nav_c2:
    if st.button("Faktor Penting", type="primary" if st.session_state.active_tab == "Faktor Penting" else "secondary", width="stretch"):
        st.session_state.active_tab = "Faktor Penting"
        st.rerun()
with nav_c3:
    if st.button("Tentang Model", type="primary" if st.session_state.active_tab == "Tentang Model" else "secondary", width="stretch"):
        st.session_state.active_tab = "Tentang Model"
        st.rerun()

with nav_r:
    render_html(
        f"""
        <div style="display:flex;justify-content:flex-end;align-items:center;gap:8px;padding:6px 0;">
          <span style="background:#1F1F23;border:1px solid #2E2E35;color:#E4E4E7;padding:6px 12px;border-radius:999px;font-size:0.78rem;font-weight:600;">
            ● {meta['model']} · F1 {meta['metrics']['F1']:.3f}
          </span>
        </div>
        """
    )

st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 1: PREDIKSI (FinPoint Bento Dashboard + Input Form)
# ---------------------------------------------------------------------------
if st.session_state.active_tab == "Prediksi":
    vals = st.session_state.vals
    p, pred = predict_profile(vals)
    stay_p = 1.0 - p
    stability_score = int(round(stay_p * 100))
    risk_score = int(round(p * 100))

    active_ticks = max(1, min(14, round(stability_score / 100 * 14)))
    ticks_html = "".join(
        f'<span style="display:inline-block;width:3px;height:14px;border-radius:2px;margin-right:2px;background:{"#FACC15" if i < 9 else "#6EE7A0" if i < active_ticks else "#3F3F46"};"></span>'
        if i < active_ticks
        else '<span style="display:inline-block;width:3px;height:14px;border-radius:2px;margin-right:2px;background:#3F3F46;"></span>'
        for i in range(14)
    )

    # --- ROW 1: HERO BENTO CARD ---
    render_html('<div id="hasil-prediksi"></div>')
    with st.container():
        render_html(
            f"""
            <div class="bento-card" style="padding-bottom:14px;">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:4px;">
                <div style="font-size:1.15rem;font-weight:700;color:#FFFFFF;">Performa & Risiko Retensi Peserta</div>
                <div style="display:flex;align-items:center;gap:10px;">
                  <div>{ticks_html}</div>
                  <span style="font-weight:700;color:#FFFFFF;font-size:0.95rem;">{stability_score}</span>
                  <span style="color:#9CA3AF;font-size:0.82rem;">Skor Stabilitas</span>
                </div>
                <div style="background:#1F1F23;border:1px solid #2E2E35;padding:6px 14px;border-radius:999px;font-size:0.8rem;color:#D4D4D8;">
                  Ambang Model · 22 Fitur Aktif
                </div>
              </div>
            </div>
            """
        )

        hero_l, hero_r = st.columns([5, 7], gap="medium")

        with hero_l:
            badge_cls = "pill-badge-green" if pred == 0 else "pill-badge-red"
            badge_txt = "↗ Stabil" if pred == 0 else "↘ Risiko Pindah"
            render_html(
                f"""
                <div class="bento-card" style="height:100%;">
                  <div style="color:#9CA3AF;font-size:0.85rem;margin-bottom:4px;">Probabilitas Bertahan</div>
                  <div style="display:flex;align-items:center;gap:12px;margin-bottom:18px;">
                    <span style="font-size:2.35rem;font-weight:800;letter-spacing:-0.03em;color:#FFFFFF;">{stay_p:.1%}</span>
                    <span class="{badge_cls}">{badge_txt}</span>
                  </div>
                  <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
                    <div class="bento-subcard">
                      <div class="bar-label"><span class="tick-green"></span>Kepuasan Kerja</div>
                      <div style="font-size:1.25rem;font-weight:700;color:#FFFFFF;">{vals['skor_kepuasan_kerja']:.1f} <span style="font-size:0.78rem;color:#9CA3AF;">/100</span></div>
                    </div>
                    <div class="bento-subcard">
                      <div class="bar-label"><span class="tick-orange"></span>Kenaikan Gaji</div>
                      <div style="font-size:1.25rem;font-weight:700;color:#FFFFFF;">{vals['persentase_kenaikan_gaji']:.2f}%</div>
                    </div>
                    <div class="bento-subcard">
                      <div class="bar-label"><span class="tick-orange"></span>Estimasi Gaji</div>
                      <div style="font-size:1.25rem;font-weight:700;color:#FFFFFF;">Rp {vals['estimasi_gaji_bulanan_juta']:.1f} jt</div>
                    </div>
                    <div class="bento-subcard">
                      <div class="bar-label"><span class="tick-green"></span>Akses LinkedIn</div>
                      <div style="font-size:1.1rem;font-weight:700;color:#FFFFFF;text-transform:capitalize;">{vals['akses_lamaran_linkedin']}</div>
                    </div>
                  </div>
                </div>
                """
            )

        with hero_r:
            status_label = "Berpotensi Ingin Pindah" if pred == 1 else "Tidak Ingin Pindah"
            curve_svg = build_satisfaction_curve_svg(vals, p)
            render_html(
                f"""
                <div class="hero-orange">
                  <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span style="font-size:0.88rem;font-weight:600;color:rgba(255,255,255,0.9);">Probabilitas Ingin Pindah Kerja</span>
                    <span style="font-size:0.75rem;color:rgba(255,255,255,0.8);">Simulasi Kepuasan (30–90)</span>
                  </div>
                  <div style="display:flex;align-items:center;gap:12px;margin:4px 0 6px 0;">
                    <span style="font-size:2.45rem;font-weight:800;letter-spacing:-0.03em;color:#FFFFFF;">{p:.1%}</span>
                    <span class="pill-badge-white">{status_label}</span>
                  </div>
                  {curve_svg}
                </div>
                """
            )

    # --- ROW 2: WATCHLIST STRIP (TOP 4 DRIVERS WITH MINI SPARKLINE DIAGRAMS) ---
    top4 = imp.head(4).reset_index(drop=True)
    badge_colors = ["#FFFFFF", "#3B82F6", "#FACC15", "#6EE7A0"]
    badge_icons = ["★", "💼", "📈", "🔗"]
    spark_paths = [
        ("M2,18 Q10,6 18,14 T36,10 T48,16", "#F0441A"),
        ("M2,16 Q12,18 22,10 T38,14 T48,6", "#6EE7A0"),
        ("M2,14 Q14,8 24,16 T38,8 T48,12", "#FACC15"),
        ("M2,18 Q12,14 22,12 T36,6 T48,8", "#6EE7A0"),
    ]
    watch_items = []
    for idx, row in top4.iterrows():
        fname = row["fitur"]
        fval = vals.get(fname, "-")
        fval_str = f"{fval:.1f}" if isinstance(fval, float) else str(fval).title()
        spath, scolor = spark_paths[idx % len(spark_paths)]
        watch_items.append(
            f"""
            <div style="display:flex;align-items:center;gap:10px;">
              <div style="width:36px;height:36px;border-radius:50%;background:{badge_colors[idx]};color:#0D0D0F;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:0.95rem;flex-shrink:0;">{badge_icons[idx]}</div>
              <div>
                <div style="font-size:0.75rem;color:#9CA3AF;">{SHORT_LABEL.get(fname, fname)}</div>
                <div style="font-size:0.95rem;font-weight:700;color:#FFFFFF;">{fval_str} <span style="font-size:0.75rem;color:#6EE7A0;font-weight:600;">+{row['penurunan_F1']:.3f} F1</span></div>
              </div>
              <svg width="52" height="24" viewBox="0 0 50 24" style="margin-left:4px;flex-shrink:0;">
                <path d="{spath}" fill="none" stroke="{scolor}" stroke-width="2" stroke-linecap="round"/>
              </svg>
            </div>
            """
        )

    render_html(
        f"""
        <div class="bento-card" style="padding:14px 22px;">
          <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px;">
            <div style="font-size:0.88rem;font-weight:600;color:#9CA3AF;min-width:110px;">Fitur Penggerak</div>
            {''.join(watch_items)}
          </div>
        </div>
        """
    )

    # --- ROW 3: BOTTOM 3-COLUMN BENTO ---
    b1, b2, b3 = st.columns([5, 3.5, 3.5], gap="medium")

    with b1:
        max_imp = float(top4["penurunan_F1"].max()) if len(top4) else 1.0
        bar_colors = ["#F0441A", "#FACC15", "#FFFFFF", "#3F3F46"]
        bar_text_colors = ["#FFFFFF", "#0D0D0F", "#0D0D0F", "#E4E4E7"]
        bars_html = ""
        for idx, row in top4.iterrows():
            rel_pct = int(round((float(row["penurunan_F1"]) / max_imp) * 88))
            rel_pct = max(rel_pct, 24)
            fname = SHORT_LABEL.get(row["fitur"], row["fitur"])
            bars_html += f"""
            <div style="flex:1;display:flex;flex-direction:column;align-items:center;">
              <div style="width:100%;height:135px;border-radius:12px;background:repeating-linear-gradient(45deg,#1D1D21,#1D1D21 4px,#25252B 4px,#25252B 8px);display:flex;align-items:flex-end;overflow:hidden;border:1px solid #2A2A30;">
                <div style="width:100%;height:{rel_pct}%;background:{bar_colors[idx]};border-radius:10px;padding:8px 10px;color:{bar_text_colors[idx]};font-weight:700;font-size:0.82rem;">
                  {row['penurunan_F1']:.3f}
                </div>
              </div>
              <div style="font-size:0.74rem;color:#9CA3AF;margin-top:8px;text-align:center;">{fname}</div>
            </div>
            """

        render_html(
            f"""
            <div class="bento-card" style="height:100%;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
                <span style="font-size:0.95rem;font-weight:700;color:#FFFFFF;">Kontribusi Fitur Utama (ΔF1)</span>
                <span style="background:#1F1F23;border:1px solid #2E2E35;padding:4px 10px;border-radius:999px;font-size:0.75rem;color:#A1A1AA;">Top 4</span>
              </div>
              <div style="display:flex;gap:10px;align-items:flex-end;">
                {bars_html}
              </div>
            </div>
            """
        )

    with b2:
        gauge_svg = build_risk_gauge_svg(risk_score)
        risk_note = (
            "Risiko pindah tergolong rendah & stabil."
            if risk_score < 50
            else "Risiko pindah tinggi — perlu evaluasi retensi."
        )
        render_html(
            f"""
            <div class="bento-card" style="height:100%;">
              <div style="font-size:0.95rem;font-weight:700;color:#FFFFFF;margin-bottom:4px;">Skor Risiko Pindah</div>
              <div style="font-size:2rem;font-weight:800;color:#FFFFFF;line-height:1.1;">{risk_score} <span style="font-size:1rem;font-weight:500;color:#9CA3AF;">/100</span></div>
              {gauge_svg}
              <div style="font-size:0.78rem;color:#A1A1AA;text-align:center;margin-top:2px;">{risk_note}</div>
            </div>
            """
        )

    with b3:
        insight_parts = []
        if vals["skor_kepuasan_kerja"] < 55:
            insight_parts.append("<b>Kepuasan kerja rendah</b> mendorong risiko pindah.")
        else:
            insight_parts.append("<b>Kepuasan kerja baik</b> membantu retensi peserta.")
        if vals["persentase_kenaikan_gaji"] < 5:
            insight_parts.append("Kenaikan gaji di bawah 5% meningkatkan kecenderungan pindah.")
        if vals["akses_lamaran_linkedin"] == "sering":
            insight_parts.append("Aktivitas lamaran LinkedIn <b>sering</b> menjadi sinyal kuat.")
        insight_text = " ".join(insight_parts)

        render_html(
            f"""
            <div class="bento-card" style="height:100%;display:flex;flex-direction:column;justify-content:space-between;">
              <div>
                <div style="font-size:0.95rem;font-weight:700;color:#FFFFFF;margin-bottom:10px;">✦ Insight Otomatis</div>
                <div style="font-size:0.85rem;line-height:1.55;color:#D4D4D8;">{insight_text}</div>
              </div>
              <div style="display:flex;gap:8px;margin-top:16px;">
                <span style="width:34px;height:34px;border-radius:50%;background:#1F1F23;border:1px solid #2E2E35;display:flex;align-items:center;justify-content:center;font-size:0.72rem;font-weight:700;color:#FFFFFF;">RF</span>
                <span style="width:34px;height:34px;border-radius:50%;background:#6EE7A0;display:flex;align-items:center;justify-content:center;font-size:0.72rem;font-weight:700;color:#062815;">F1</span>
                <span style="width:34px;height:34px;border-radius:50%;background:#F0441A;display:flex;align-items:center;justify-content:center;font-size:0.72rem;font-weight:700;color:#FFFFFF;">DS</span>
                <span style="width:34px;height:34px;border-radius:50%;background:#1F1F23;border:1px solid #2E2E35;display:flex;align-items:center;justify-content:center;font-size:0.72rem;font-weight:700;color:#FACC15;">ML</span>
              </div>
            </div>
            """
        )

    # --- ROW 4: INPUT FORM ---
    st.markdown(
        "<div style='font-size:1.05rem;font-weight:700;color:#FFFFFF;margin:10px 0 8px 2px;'>Parameter Profil Peserta</div>",
        unsafe_allow_html=True,
    )
    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)
        cols = [c1, c2, c3]
        new_vals = {}
        for i, c in enumerate(U.NUM_RAW):
            m = meta["num"][c]
            with cols[i % 3]:
                lo, hi = m["min"], m["max"]
                cur = vals[c]
                if c == "jumlah_modul_selesai":
                    new_vals[c] = st.number_input(LABEL[c], int(lo), int(hi), int(cur), help=HELP.get(c))
                else:
                    new_vals[c] = st.number_input(LABEL[c], float(lo), float(hi), float(cur), help=HELP.get(c))
        for i, c in enumerate(U.CAT_RAW):
            opts = meta["cat"][c]
            idx = opts.index(vals[c]) if vals[c] in opts else 0
            with cols[i % 3]:
                new_vals[c] = st.selectbox(LABEL[c], opts, index=idx, help=HELP.get(c))

        if st.form_submit_button("Prediksi Keinginan Pindah Kerja", type="primary"):
            st.session_state.vals = new_vals
            st.session_state.just_predicted = True
            st.session_state.predict_count = st.session_state.get("predict_count", 0) + 1
            st.rerun()

    if st.session_state.pop("just_predicted", False):
        run_id = st.session_state.get("predict_count", 0)
        status_toast = "Berpotensi ingin pindah kerja" if pred == 1 else "Tidak ingin pindah kerja"
        st.toast(f"Prediksi diperbarui: {status_toast} ({p:.1%})", icon="🧭")
        components.html(
            f"""
            <!-- run {run_id} -->
            <script>
              setTimeout(function() {{
                const doc = window.parent.document;
                const el = doc.getElementById("hasil-prediksi");
                if (el) {{
                  el.scrollIntoView({{ behavior: "smooth", block: "start" }});
                }} else {{
                  window.parent.scrollTo({{ top: 0, behavior: "smooth" }});
                }}
              }}, 120);
            </script>
            """,
            height=0,
        )

# ---------------------------------------------------------------------------
# TAB 2: FAKTOR PENTING
# ---------------------------------------------------------------------------
elif st.session_state.active_tab == "Faktor Penting":
    render_html(
        """
        <div class="bento-card">
          <div style="font-size:1.2rem;font-weight:700;color:#FFFFFF;margin-bottom:4px;">Faktor yang Paling Memengaruhi Prediksi</div>
          <div style="font-size:0.85rem;color:#9CA3AF;">Permutation importance: penurunan F1 pada data uji saat nilai fitur diacak. Semakin besar, semakin penting.</div>
        </div>
        """
    )
    top = imp.head(12).copy()
    top["fitur_label"] = top["fitur"].map(lambda x: LABEL.get(x, x))
    c_left, c_right = st.columns([6, 6], gap="medium")
    with c_left:
        st.bar_chart(top.set_index("fitur_label")["penurunan_F1"], horizontal=True, color="#F0441A")
    with c_right:
        st.dataframe(
            top[["fitur_label", "penurunan_F1", "std"]].rename(
                columns={"fitur_label": "Fitur", "penurunan_F1": "Penurunan F1", "std": "Std"}
            ).round(4),
            hide_index=True,
            width="stretch",
        )

# ---------------------------------------------------------------------------
# TAB 3: TENTANG MODEL
# ---------------------------------------------------------------------------
elif st.session_state.active_tab == "Tentang Model":
    render_html(
        f"""
        <div class="bento-card">
          <div style="font-size:1.2rem;font-weight:700;color:#FFFFFF;margin-bottom:4px;">Performa Model Terpilih — {meta['model']}</div>
          <div style="font-size:0.85rem;color:#9CA3AF;">Evaluasi pada data uji bebas duplikat & bebas data leakage (tanpa kolom <code>sudah_ajukan_resign</code>).</div>
        </div>
        """
    )
    mcols = st.columns(4)
    for col, k in zip(mcols, ["Accuracy", "Precision", "Recall", "F1"]):
        col.metric(k, f"{meta['metrics'][k]:.3f}")

    st.markdown(
        f"<div style='font-size:1.05rem;font-weight:700;color:#FFFFFF;margin:18px 0 10px 2px;'>Perbandingan {len(res)} Model (4 Skenario × 3 Kategori)</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(
        res[["Skenario", "Kategori", "Model", "Accuracy", "Precision", "Recall", "F1"]].round(4),
        hide_index=True,
        width="stretch",
    )
    st.info("Kolom `sudah_ajukan_resign` sengaja tidak dipakai karena berisiko data leakage.")
