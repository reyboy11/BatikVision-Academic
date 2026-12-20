# BatikVision — Academic Streamlit Project

Aplikasi sistem temu kembali citra motif batik berbasis MobileNetV2 dan Cosine Similarity.

## Struktur project
- `app.py` — aplikasi Streamlit.
- `assets/model_terbaik_embedding.keras` — checkpoint model hasil eksperimen.
- `assets/galeri_fitur.npz` — embedding galeri retrieval (371 citra, 256 dimensi).
- `assets/meta.json` — metadata model dan kelas.
- `requirements.txt` — dependensi Python, termasuk TensorFlow 2.22.0 dan Keras 3.13.2 yang dipin sesuai metadata checkpoint.
- `run_windows.bat` — instalasi dan menjalankan aplikasi pada Windows.
- `.streamlit/config.toml` — tema dasar Streamlit.

## Dataset asli
Dataset asli disediakan sebagai arsip terpisah karena ukurannya besar. Salin ZIP dataset ke folder yang sama dengan `app.py`. Nama arsip harus mengandung teks `TEMU KEMBALI CITRA`. Aplikasi akan mengekstraknya secara otomatis ke folder `data/` pada saat dijalankan.

Alternatif: ekstrak manual hingga struktur folder menjadi:
`data/TEMU KEMBALI CITRA/batik-kawung/1.jpg`

Dataset berisi 982 citra dalam 20 folder kelas. Model dan embedding retrieval yang disediakan mencakup 10 kelas dan 371 citra. Pencarian hanya dilakukan pada citra yang memiliki embedding, sedangkan halaman koleksi dapat menampilkan seluruh dataset.

## Menjalankan pada Windows
Gunakan Python 3.10 64-bit. Checkpoint model disimpan menggunakan Keras 3.13.2, sehingga versi Keras tersebut dipasang secara eksplisit pada requirements.txt.

1. Ekstrak `BatikVision_Academic_Project.zip`.
2. Salin ZIP dataset asli ke folder `BatikVision_Academic`.
3. Klik dua kali `run_windows.bat`.
4. Tunggu instalasi dependensi selesai.
5. Script akan memeriksa versi TensorFlow dan Keras. Keras harus terdeteksi sebagai 3.13.2.
6. Buka alamat lokal yang ditampilkan Streamlit, biasanya `http://localhost:8501`.

Atau jalankan melalui CMD pada folder project:
```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install --upgrade -r requirements.txt
python -m streamlit run app.py
```

## Catatan metodologis
- Model: MobileNetV2, konfigurasi Model 3 (selective fine-tuning).
- Ukuran citra: 224 × 224 piksel.
- Dimensi embedding: 256.
- Galeri retrieval: 371 citra.
- Similarity: Cosine Similarity.
- Skor cosine adalah ukuran kedekatan vektor, bukan probabilitas klasifikasi.
- Aplikasi tidak melatih ulang model. Aplikasi menggunakan checkpoint dan embedding eksperimen yang sudah tersedia.

## Pemecahan masalah
- Jika dataset tidak terdeteksi, pastikan ZIP dataset berada sejajar dengan `app.py`.
- Jika model gagal dimuat, pastikan file `.keras`, `.npz`, dan `meta.json` tetap berada di dalam folder `assets`.
- Jangan menghapus jendela CMD selama aplikasi berjalan.
\n\n## Catatan kompatibilitas model\n\nCheckpoint `.keras` disimpan dengan Keras 3.13.2. Project menggunakan TensorFlow 2.22.0 yang menyediakan dukungan Keras 3. Jika sebelumnya pernah menginstal TensorFlow 2.15.1 di `.venv`, hapus folder `.venv` lalu jalankan ulang `run_windows.bat` agar dependensi dibuat ulang secara bersih.\n

## Diagnostik versi Keras

Checkpoint `model_terbaik_embedding.keras` mencatat `keras_version: 3.13.2`.
Karena itu, project ini mematok `keras==3.13.2`. Jika aplikasi masih menggunakan
versi lain, jalankan pada CMD di folder project:

```bat
.venv\Scripts\python.exe -m pip install --upgrade keras==3.13.2
.venv\Scripts\python.exe -c "import tensorflow as tf, keras; print(tf.__version__, keras.__version__)"
```

Output Keras yang diharapkan adalah `3.13.2`.
