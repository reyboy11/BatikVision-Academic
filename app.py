from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
ASSET_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"
MODEL_PATH = ASSET_DIR / "model_terbaik_embedding.keras"
FEATURES_PATH = ASSET_DIR / "galeri_fitur.npz"
META_PATH = ASSET_DIR / "meta.json"

st.set_page_config(
    page_title="BatikVision | Temu Kembali Citra",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Visual identity: academic research software, restrained editorial styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Libre+Baskerville:wght@400;700&display=swap');

    :root {
        --ink: #1D3448;
        --ink-soft: #536476;
        --muted: #7B8792;
        --paper: #F5F3ED;
        --surface: #FFFFFF;
        --line: #E4E0D7;
        --gold: #B6945C;
        --gold-soft: #EFE7D8;
        --navy: #193249;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', 'Segoe UI', sans-serif;
    }
    .stApp {
        background: var(--paper);
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        background: rgba(245,243,237,0.94);
    }
    [data-testid="stSidebar"] {
        background: var(--navy);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] * {
        color: #F4F1EA;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 8px 10px;
        border-radius: 7px;
        font-size: 14px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label,
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label {
        color: #E7E2D8 !important;
        font-size: 12px;
    }
    /* Selectbox: dark text on a light control surface */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #F5F3ED !important;
        border-color: #D8D1C5 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] *,
    [data-testid="stSidebar"] [data-baseweb="select"] input {
        color: #193249 !important;
    }
    [data-baseweb="popover"],
    [data-baseweb="popover"] *,
    [data-baseweb="menu"],
    [data-baseweb="menu"] * {
        background-color: #FFFFFF;
        color: #193249 !important;
    }
    [role="option"][aria-selected="true"] {
        background-color: #EFE7D8 !important;
        color: #193249 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.16);
    }
    h1, h2, h3 {
        color: var(--ink);
        letter-spacing: -0.025em;
    }
    h1, h2 {
        font-family: 'Libre Baskerville', Georgia, serif !important;
    }
    .brand-lockup {
        padding: 8px 2px 17px 2px;
    }
    .brand-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 35px;
        height: 35px;
        border: 1px solid rgba(220,190,139,0.72);
        color: #E2C28B;
        font-family: Georgia, serif;
        font-size: 15px;
        font-weight: 700;
        letter-spacing: -1px;
        margin-right: 9px;
        vertical-align: middle;
    }
    .brand-name {
        display: inline-block;
        color: #FFFFFF;
        font-family: 'Libre Baskerville', Georgia, serif;
        font-size: 20px;
        vertical-align: middle;
    }
    .brand-caption {
        color: #C1C9CE;
        font-size: 9px;
        letter-spacing: 1.65px;
        text-transform: uppercase;
        margin: 8px 0 0 2px;
    }
    .side-label {
        color: #D8BC8E;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin: 17px 0 8px 2px;
    }
    .side-note {
        color: #C1CBD1;
        font-size: 11px;
        line-height: 1.65;
    }
    .page-eyebrow {
        color: #9A7846;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.8px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .page-title {
        color: var(--ink);
        font-family: 'Libre Baskerville', Georgia, serif;
        font-size: 30px;
        font-weight: 700;
        line-height: 1.25;
        margin: 0;
    }
    .page-description {
        color: var(--ink-soft);
        font-size: 14px;
        line-height: 1.7;
        max-width: 850px;
        margin-top: 9px;
    }
    .title-rule {
        width: 58px;
        height: 3px;
        background: var(--gold);
        margin: 17px 0 24px 0;
    }
    .metric {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 15px 17px 14px 17px;
        min-height: 94px;
    }
    .metric-label {
        color: var(--muted);
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.15px;
        text-transform: uppercase;
    }
    .metric-value {
        color: var(--ink);
        font-family: 'Libre Baskerville', Georgia, serif;
        font-size: 27px;
        font-weight: 700;
        margin-top: 7px;
        line-height: 1.1;
    }
    .metric-caption {
        color: var(--muted);
        font-size: 11px;
        margin-top: 5px;
    }
    .section-heading {
        color: var(--ink);
        font-family: 'Libre Baskerville', Georgia, serif;
        font-size: 19px;
        font-weight: 700;
        margin: 4px 0 5px 0;
    }
    .section-description {
        color: var(--muted);
        font-size: 12px;
        line-height: 1.6;
        margin-bottom: 14px;
    }
    .panel-heading {
        color: var(--ink);
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .small-caps {
        color: #92764E;
        font-size: 9px;
        font-weight: 700;
        letter-spacing: 1.25px;
        text-transform: uppercase;
    }
    .query-panel {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 11px;
        padding: 18px;
    }
    .result-rank {
        color: #A27F4C;
        font-size: 9px;
        font-weight: 700;
        letter-spacing: 1.3px;
        text-transform: uppercase;
        margin-top: 9px;
    }
    .result-class {
        color: var(--ink);
        font-size: 13px;
        font-weight: 700;
        margin-top: 3px;
    }
    .result-score {
        color: var(--ink-soft);
        font-size: 11px;
        margin-top: 4px;
    }
    .notice {
        background: #F0EBDD;
        border-left: 3px solid var(--gold);
        border-radius: 4px 8px 8px 4px;
        padding: 11px 14px;
        color: #5D5B52;
        font-size: 12px;
        line-height: 1.65;
        margin: 10px 0 16px 0;
    }
    .empty-state {
        background: #FFFFFF;
        border: 1px dashed #CFC8BA;
        border-radius: 10px;
        padding: 35px 20px;
        text-align: center;
        color: var(--muted);
    }
    .empty-state strong {
        display: block;
        color: var(--ink);
        font-size: 15px;
        margin-bottom: 5px;
    }
    .stButton > button {
        background: var(--ink);
        color: #FFFFFF;
        border: 1px solid var(--ink);
        border-radius: 7px;
        font-weight: 600;
        min-height: 42px;
        padding: 8px 18px;
    }
    .stButton > button:hover {
        background: #294A63;
        color: #FFFFFF;
        border-color: #294A63;
    }
    .stDownloadButton > button {
        border-radius: 7px;
    }
    div[data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1px dashed #C9C1B3;
        border-radius: 9px;
        padding: 10px;
    }
    div[data-testid="stSelectbox"] > label,
    div[data-testid="stTextInput"] > label {
        color: var(--ink-soft);
        font-size: 12px;
        font-weight: 600;
    }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 9px;
        padding: 13px 15px;
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-size: 11px;
    }
    [data-testid="stMetricValue"] {
        color: var(--ink);
        font-family: 'Libre Baskerville', Georgia, serif;
    }
    .footer {
        border-top: 1px solid var(--line);
        color: #87919A;
        font-size: 10px;
        letter-spacing: .3px;
        margin-top: 38px;
        padding: 14px 0 5px 0;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Dataset discovery and safe extraction
# ---------------------------------------------------------------------------
def safe_extract_dataset(zip_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if os.path.commonpath([str(root), str(target)]) != str(root):
                continue
            archive.extract(member, destination)


def find_dataset_root() -> Path | None:
    candidates = [
        DATA_DIR / "TEMU KEMBALI CITRA",
        ROOT / "TEMU KEMBALI CITRA",
        DATA_DIR,
    ]
    for candidate in candidates:
        if candidate.exists() and any(
            p.is_dir() and p.name.lower().startswith("batik-")
            for p in candidate.iterdir()
        ):
            return candidate

    if DATA_DIR.exists():
        for candidate in DATA_DIR.rglob("TEMU KEMBALI CITRA"):
            if candidate.is_dir() and any(
                p.is_dir() and p.name.lower().startswith("batik-")
                for p in candidate.iterdir()
            ):
                return candidate
    return None


def prepare_dataset() -> tuple[Path | None, str]:
    existing = find_dataset_root()
    if existing is not None:
        return existing, "ready"

    archives = [
        p for p in ROOT.glob("*.zip")
        if "TEMU KEMBALI CITRA" in p.name.upper()
    ]
    if not archives:
        return None, "missing"

    try:
        safe_extract_dataset(archives[0], DATA_DIR)
        found = find_dataset_root()
        return (found, "extracted") if found else (None, "not_found")
    except Exception as exc:
        return None, f"error:{exc}"


DATASET_ROOT, DATASET_STATUS = prepare_dataset()


@st.cache_data(show_spinner=False)
def get_dataset_records(root_string: str) -> list[dict[str, str]]:
    root = Path(root_string)
    records: list[dict[str, str]] = []
    if not root.exists():
        return records

    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir() or not class_dir.name.lower().startswith("batik-"):
            continue
        class_name = class_dir.name.replace("batik-", "", 1)
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".webp"
            }:
                records.append({
                    "class_folder": class_dir.name,
                    "class_name": class_name,
                    "path": str(image_path),
                    "filename": image_path.name,
                })
    return records


def resolve_gallery_path(original_path: str) -> Path | None:
    if DATASET_ROOT is None:
        return None
    parts = Path(original_path.replace("\\", "/")).parts
    if len(parts) < 2:
        return None
    candidate = DATASET_ROOT / parts[-2] / parts[-1]
    return candidate if candidate.exists() else None


def display_class(class_name: str) -> str:
    return class_name.replace("-", " ").title()


# ---------------------------------------------------------------------------
# Model and retrieval
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model dan representasi fitur galeri...")
def load_retrieval_assets():
    import tensorflow as tf
    import keras

    with META_PATH.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    installed_keras = getattr(keras, "__version__", "tidak diketahui")
    installed_tensorflow = getattr(tf, "__version__", "tidak diketahui")
    if installed_keras != "3.13.2":
        raise RuntimeError(
            "Versi Keras belum sesuai dengan checkpoint. "
            f"Versi terpasang: Keras {installed_keras}, TensorFlow {installed_tensorflow}. "
            "Checkpoint ini disimpan menggunakan Keras 3.13.2. "
            "Jalankan: python -m pip install --upgrade keras==3.13.2"
        )

    try:
        # Checkpoint metadata identifies Keras 3.13.2 as its saving version.
        model = keras.models.load_model(MODEL_PATH, compile=False)
    except Exception as exc:
        raise RuntimeError(
            "Checkpoint MobileNetV2 masih gagal dimuat meskipun Keras 3.13.2 "
            f"terdeteksi (TensorFlow {installed_tensorflow}). "
            "Pastikan instalasi dilakukan pada environment project yang sama. "
            f"Detail teknis: {exc}"
        ) from exc

    archive = np.load(FEATURES_PATH, allow_pickle=False)
    features = archive["features"].astype(np.float32)
    labels = archive["labels"].astype(np.int32)
    paths = archive["paths"].astype(str)

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    normalized_features = features / (norms + 1e-12)
    return tf, model, meta, normalized_features, labels, paths


def preprocess_query(image: Image.Image, tf, meta: dict[str, Any]) -> np.ndarray:
    image_size = int(meta.get("img_size", 224))
    array = np.asarray(
        image.convert("RGB").resize((image_size, image_size))
    ).astype(np.uint8)

    if bool(meta.get("use_clahe", False)):
        import cv2
        lab = cv2.cvtColor(array, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(8, 8)
        ).apply(lab[:, :, 0])
        array = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    import keras
    array = keras.applications.mobilenet_v2.preprocess_input(
        array.astype(np.float32)
    )
    return array[None, ...]


def run_retrieval(image: Image.Image, top_k: int):
    tf, model, meta, gallery_features, gallery_labels, gallery_paths = (
        load_retrieval_assets()
    )
    query_batch = preprocess_query(image, tf, meta)
    query_vector = model.predict(query_batch, verbose=0)[0].astype(np.float32)
    query_vector /= np.linalg.norm(query_vector) + 1e-12

    similarities = gallery_features @ query_vector
    ranked_indices = np.argsort(-similarities)

    results = []
    for index in ranked_indices:
        image_path = resolve_gallery_path(gallery_paths[index])
        if image_path is None:
            continue
        label_index = int(gallery_labels[index])
        if label_index < 0 or label_index >= len(meta["class_names"]):
            continue
        results.append({
            "path": str(image_path),
            "class_name": meta["class_names"][label_index],
            "score": float(similarities[index]),
            "rank": len(results) + 1,
        })
        if len(results) >= top_k:
            break
    return results, meta


# ---------------------------------------------------------------------------
# Sidebar navigation and controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <span class="brand-mark">BV</span><span class="brand-name">BatikVision</span>
            <div class="brand-caption">Image Retrieval Research Project</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown('<div class="side-label">Navigasi</div>', unsafe_allow_html=True)
    selected_page = st.radio(
        "Halaman",
        ["Pencarian Citra", "Koleksi Dataset", "Metode dan Model"],
        label_visibility="collapsed",
        key="academic_navigation",
    )

    st.markdown("---")
    st.markdown('<div class="side-label">Pengaturan pencarian</div>', unsafe_allow_html=True)
    st.caption("Jumlah hasil yang ditampilkan")
    top_k = st.radio(
        "Pilih jumlah hasil",
        options=[5, 10, 15, 20],
        index=0,
        format_func=lambda value: f"Top-{value}",
        key="academic_top_k_radio",
        label_visibility="collapsed",
    )
    show_scores = st.checkbox(
        "Tampilkan skor kemiripan",
        value=True,
        key="academic_show_scores",
    )
    st.markdown(
        """
        <div class="side-note" style="margin-top:10px;">
        Metode pembandingan<br><b>Cosine Similarity</b><br><br>
        Ekstraktor fitur<br><b>MobileNetV2</b>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        '<div class="side-note">Proyek Mata Kuliah<br><b>Temu Kembali Citra</b></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main header and dataset summary
# ---------------------------------------------------------------------------
records = get_dataset_records(str(DATASET_ROOT)) if DATASET_ROOT else []
dataset_classes = sorted({item["class_name"] for item in records})
dataset_count = len(records)
model_classes = []

try:
    with META_PATH.open("r", encoding="utf-8") as f:
        metadata_for_header = json.load(f)
    model_classes = metadata_for_header.get("class_names", [])
except Exception:
    metadata_for_header = {}

st.markdown(
    """
    <div class="page-eyebrow">Sistem temu kembali citra · Computer Vision</div>
    <div class="page-title">BatikVision</div>
    <div class="page-description">
    Sistem pencarian citra motif batik berdasarkan karakteristik visual.
    Representasi fitur diekstraksi menggunakan MobileNetV2 dan dibandingkan
    dengan galeri citra melalui Cosine Similarity.
    </div>
    <div class="title-rule"></div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
metrics = [
    ("Citra dataset", f"{dataset_count:,}" if DATASET_ROOT else "—", "Koleksi citra asli"),
    ("Kelas dataset", str(len(dataset_classes)) if DATASET_ROOT else "—", "Folder kelas yang terdeteksi"),
    ("Citra galeri", "371", "Embedding yang tersedia"),
    ("Kelas model", str(len(model_classes)) if model_classes else "10", "Label pada model terlatih"),
]
for column, (label, value, caption) in zip([k1, k2, k3, k4], metrics):
    with column:
        st.markdown(
            f'<div class="metric"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div>'
            f'<div class="metric-caption">{caption}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")


# ---------------------------------------------------------------------------
# Page 1: Search
# ---------------------------------------------------------------------------
if selected_page == "Pencarian Citra":
    st.markdown('<div class="section-heading">Pencarian berdasarkan citra</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">Masukkan satu citra batik sebagai query. Sistem akan '
        'mengekstraksi fitur visual, menghitung kemiripan terhadap galeri, dan mengurutkan '
        'citra berdasarkan skor tertinggi.</div>',
        unsafe_allow_html=True,
    )

    query_col, output_col = st.columns([0.88, 1.45], gap="large")

    with query_col:
        with st.container(border=True):
            st.markdown('<div class="panel-heading">1. Citra query</div>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Pilih gambar batik",
                type=["jpg", "jpeg", "png", "webp"],
                help="Format yang didukung: JPG, JPEG, PNG, dan WEBP.",
                key="academic_query_upload",
            )

            query_image = None
            if uploaded_file is not None:
                try:
                    query_image = Image.open(uploaded_file).convert("RGB")
                    st.image(query_image, caption="Pratinjau citra query", use_container_width=True)
                except Exception:
                    st.error("File tidak dapat dibaca sebagai citra.")
                    query_image = None
            else:
                st.markdown(
                    '<div class="empty-state"><strong>Belum ada citra dipilih</strong>'
                    'Unggah citra batik untuk memulai proses pencarian.</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("")
            search_clicked = st.button(
                "Jalankan pencarian",
                type="primary",
                use_container_width=True,
                disabled=query_image is None,
            )

            if search_clicked and query_image is not None:
                if DATASET_ROOT is None:
                    st.error(
                        "Folder dataset belum ditemukan. Letakkan ZIP dataset asli "
                        "di folder project yang sama dengan app.py, kemudian jalankan ulang aplikasi."
                    )
                else:
                    try:
                        with st.spinner("Mengekstraksi fitur dan menghitung kemiripan..."):
                            found_results, found_meta = run_retrieval(query_image, int(top_k))
                        st.session_state["academic_results"] = found_results
                        st.session_state["academic_query_name"] = uploaded_file.name
                        st.session_state["academic_query_bytes"] = uploaded_file.getvalue()
                        st.session_state["academic_meta"] = found_meta
                    except Exception as exc:
                        st.error(f"Proses pencarian belum berhasil: {exc}")

            st.markdown(
                '<div class="notice">Catatan: skor Cosine Similarity menunjukkan kedekatan '
                'representasi fitur, bukan probabilitas kebenaran kelas.</div>',
                unsafe_allow_html=True,
            )

    with output_col:
        st.markdown('<div class="panel-heading">2. Hasil temu kembali</div>', unsafe_allow_html=True)
        results = st.session_state.get("academic_results", [])
        if results:
            st.markdown(
                f'<div class="section-description">Menampilkan {len(results)} citra dengan '
                'skor kemiripan tertinggi pada galeri retrieval.</div>',
                unsafe_allow_html=True,
            )
            result_columns = st.columns(3)
            for i, item in enumerate(results):
                with result_columns[i % 3]:
                    with st.container(border=True):
                        st.image(item["path"], use_container_width=True)
                        st.markdown(
                            f'<div class="result-rank">Peringkat {item["rank"]:02d}</div>'
                            f'<div class="result-class">{display_class(item["class_name"])}</div>',
                            unsafe_allow_html=True,
                        )
                        if show_scores:
                            st.markdown(
                                f'<div class="result-score">Cosine Similarity: '
                                f'<b>{item["score"]:.4f}</b></div>',
                                unsafe_allow_html=True,
                            )
            if show_scores:
                st.markdown('<div class="panel-heading" style="margin-top:18px;">Perbandingan skor hasil</div>', unsafe_allow_html=True)
                score_frame = pd.DataFrame({
                    "Peringkat": [f"#{r['rank']}" for r in results],
                    "Skor cosine": [r["score"] for r in results],
                }).set_index("Peringkat")
                st.bar_chart(score_frame, height=190)
        else:
            st.markdown(
                '<div class="empty-state"><strong>Hasil pencarian akan ditampilkan di sini</strong>'
                'Setelah citra query dipilih, jalankan pencarian untuk melihat urutan citra '
                'yang paling mirip.</div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page 2: Dataset gallery
# ---------------------------------------------------------------------------
elif selected_page == "Koleksi Dataset":
    st.markdown('<div class="section-heading">Koleksi citra batik</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">Jelajahi koleksi dataset asli berdasarkan kategori '
        'motif. Halaman ini menampilkan dataset, bukan hanya subset galeri yang digunakan '
        'pada proses retrieval.</div>',
        unsafe_allow_html=True,
    )

    if not records:
        st.warning(
            "Dataset belum ditemukan. Salin ZIP dataset asli ke folder project yang sama "
            "dengan app.py, atau ekstrak ke folder data/TEMU KEMBALI CITRA."
        )
    else:
        class_counts = pd.Series(
            [item["class_name"] for item in records]
        ).value_counts().sort_index()
        stat_a, stat_b = st.columns(2)
        stat_a.metric("Jumlah citra", f"{len(records):,}")
        stat_b.metric("Jumlah kategori", len(class_counts))

        filter_col, page_col = st.columns([2, 1])
        with filter_col:
            selected_class = st.selectbox(
                "Filter kelas motif",
                ["Seluruh kelas"] + [display_class(name) for name in sorted(class_counts.index)],
            )
        with page_col:
            page_size = st.selectbox("Citra per halaman", [12, 24, 36, 48], index=1)

        if selected_class == "Seluruh kelas":
            filtered_records = records
        else:
            selected_key = selected_class.lower().replace(" ", "-")
            filtered_records = [item for item in records if item["class_name"] == selected_key]

        total_pages = max(1, (len(filtered_records) + page_size - 1) // page_size)
        page_number = st.selectbox(
            "Halaman",
            options=list(range(1, total_pages + 1)),
            format_func=lambda n: f"{n} dari {total_pages}",
        )
        start_index = (page_number - 1) * page_size
        page_records = filtered_records[start_index:start_index + page_size]
        st.caption(
            f"Menampilkan {len(page_records)} dari {len(filtered_records):,} citra pada filter ini."
        )

        gallery_columns = st.columns(4)
        for index, item in enumerate(page_records):
            with gallery_columns[index % 4]:
                with st.container(border=True):
                    st.image(item["path"], use_container_width=True)
                    st.markdown(
                        f'<div class="result-class">{display_class(item["class_name"])}</div>'
                        f'<div class="result-score">{item["filename"]}</div>',
                        unsafe_allow_html=True,
                    )

        st.markdown('<div class="section-heading" style="margin-top:25px;">Komposisi dataset per kelas</div>', unsafe_allow_html=True)
        chart_data = pd.DataFrame({
            "Kelas": [display_class(name) for name in class_counts.index],
            "Jumlah citra": class_counts.values,
        }).set_index("Kelas")
        st.bar_chart(chart_data, height=390)


# ---------------------------------------------------------------------------
# Page 3: Method and model
# ---------------------------------------------------------------------------
elif selected_page == "Metode dan Model":
    st.markdown('<div class="section-heading">Metode dan konfigurasi model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">Ringkasan alur kerja sistem temu kembali citra '
        'dan konfigurasi model yang digunakan pada eksperimen.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="panel-heading">Alur pemrosesan</div>', unsafe_allow_html=True)
    flow = [
        ("01", "Citra query", "Pengguna memasukkan citra batik sebagai masukan sistem."),
        ("02", "Pra-pemrosesan", "Citra dikonversi ke RGB, diubah ukurannya menjadi 224 × 224 piksel, dan dinormalisasi."),
        ("03", "Ekstraksi fitur", "MobileNetV2 menghasilkan representasi fitur berdimensi 256."),
        ("04", "Pengukuran kemiripan", "Vektor query dibandingkan dengan vektor galeri menggunakan Cosine Similarity."),
        ("05", "Pemeringkatan", "Citra diurutkan berdasarkan skor kemiripan, kemudian hasil teratas ditampilkan."),
    ]
    flow_cols = st.columns(5)
    for col, (number, title, description) in zip(flow_cols, flow):
        with col:
            with st.container(border=True):
                st.markdown(f'<div class="small-caps">Tahap {number}</div>', unsafe_allow_html=True)
                st.markdown(f"**{title}**")
                st.caption(description)

    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="panel-heading">Konfigurasi model</div>', unsafe_allow_html=True)
            st.write("**Arsitektur dasar:** MobileNetV2")
            st.write("**Konfigurasi eksperimen:** Model 3")
            st.write("**Strategi pelatihan:** Selective fine-tuning")
            st.write("**Dimensi embedding:** 256")
            st.write("**Ukuran masukan:** 224 × 224 piksel")
            st.write("**Metode kemiripan:** Cosine Similarity")
    with right:
        with st.container(border=True):
            st.markdown('<div class="panel-heading">Informasi checkpoint dan galeri</div>', unsafe_allow_html=True)
            try:
                meta = metadata_for_header
                st.metric("Jumlah citra galeri", int(meta.get("gallery_size", 371)))
                st.metric(
                    "mAP validasi pada metadata",
                    f'{float(meta.get("validation_mAP_cosine_percent", 0)):.2f}%',
                )
                st.caption(
                    f"Skenario: {meta.get('scenario', '—')} · "
                    f"{meta.get('scenario_description', '—')}"
                )
            except Exception:
                st.info("Metadata checkpoint tidak dapat dibaca.")

    st.markdown('<div class="section-heading" style="margin-top:22px;">Cakupan dataset dan model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="notice"><b>Perbedaan cakupan:</b> dataset asli memuat 20 kategori motif, '
        'sedangkan model dan embedding retrieval yang tersedia mencakup 10 kategori dan '
        '371 citra. Galeri dataset dapat menampilkan seluruh kategori, tetapi pencarian '
        'berbasis model hanya mengembalikan citra dari subset yang telah memiliki embedding. '
        'Dengan demikian, aplikasi tidak mengklaim model telah dilatih untuk seluruh 20 kelas.</div>',
        unsafe_allow_html=True,
    )

    if model_classes:
        st.markdown("**Kelas yang didukung model retrieval**")
        class_labels = [display_class(name) for name in model_classes]
        st.write(" · ".join(class_labels))

    if dataset_classes:
        st.markdown("**Kelas yang tersedia pada dataset asli**")
        st.write(" · ".join(display_class(name) for name in dataset_classes))


st.markdown(
    '<div class="footer">BatikVision · Sistem Temu Kembali Citra Motif Batik · '
    'MobileNetV2 dan Cosine Similarity</div>',
    unsafe_allow_html=True,
)
