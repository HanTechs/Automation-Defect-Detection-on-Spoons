# Sistem Inspeksi Quality Control Otomatis Produk Sendok (`PBLIF3-MD02`)

Aplikasi **Web Dashboard Inspeksi Quality Control (QC) Real-Time** berbasis Computer Vision dan **YOLO26** (*Ultralytics*) untuk mendeteksi kelayakan fisik produk sendok secara biner (**OK / PASS** vs **NG / REJECT**). Proyek ini dikembangkan untuk mata kuliah **IF314 Proyek Inovasi Agile**, Program Studi Teknik Informatika, Politeknik Negeri Batam (2026).

- **Repositori Resmi:** https://github.com/HanTechs/Automation-Defect-Detection-on-Spoons.git
- **GitHub Project Board (`#6`):** https://github.com/users/HanTechs/projects/6
- **Laporan PBL Revisi (Sprint 1–3):** [docs/LAPORAN_PBL_REVISI.md](docs/LAPORAN_PBL_REVISI.md)

---

## Tim Pengembang

| NIM | Nama | Peran Teknis |
| :--- | :--- | :--- |
| `3312511005` | **Muhammad Farhan** (`@HanTechs`) | Ketua — Backend Flask, AI Model YOLO26, Integrasi Kamera, & GitHub |
| `3312511014` | **M. Khairil Candra** | Anggota — Frontend UI/UX Dashboard & Pengujian |

**Manajer Proyek / Klien:** Syam Sarosa

---

## Fitur Utama

1. **Smart Hybrid Two-Stage YOLO26 (`core/detector.py`)**:
   - **Stage 1 (COCO Gatekeeper):** Menggunakan `models/yolo26n.pt` untuk memvalidasi objek peralatan makan (`fork`, `knife`, `spoon`) serta penyaringan geometri (`area >= 1500` px², rasio aspek `1.5–9.0`).
   - **Stage 2 (Klasifikasi Biner OK/NG):** Menggunakan model kustom `models/best.pt` (`0: NG`, `1: OK`) dengan threshold adaptif (`ng_conf_thresh=0.25`, `conf_thresh=0.40` di `app.py`) dan prioritas deteksi cacat (`NG`).
2. **Mode Optimasi Stainless Steel (Anti-Glare CLAHE)**:
   - Pra-pemrosesan CLAHE pada kanal L ruang warna LAB (`clipLimit=1.3`, `tileGridSize=(8, 8)`) untuk meredam pantulan cahaya berlebih pada permukaan sendok logam.
3. **Manajemen Kamera Manual & Fallback (`core/camera.py`)**:
   - Mendukung **Kamera Laptop (`0`)** dan **IP Webcam HP** (`HTTP/MJPEG/RTSP`) dengan URL persisten di `camera_config.json`, pengecekan port cepat (`socket` pre-check), auto-reconnect periodik, serta tampilan fallback `KAMERA STANDBY`.
4. **Web Dashboard Kiosk Mode & Ekspor CSV (`templates/index.html`, `app.py`)**:
   - Live streaming MJPEG (`/video_feed`), status kualifikasi (`STANDBY`, `PASS (OK)`, `DEFECT (NG)`), rekap batch (`Total`, `OK`, `NG`), reset counter dengan modal konfirmasi, log 50 entri terakhir, dan ekspor riwayat inspeksi ke CSV (`/api/export_csv`).

---

## Struktur Proyek

```text
├── app.py                   # Entry point server Flask & REST API
├── train.py                 # Skrip pelatihan model YOLO26 pada Dataset/data.yaml
├── camera_config.json       # Konfigurasi URL IP Webcam persisten
├── requirements.txt         # Dependensi Python proyek
├── yolo26n.pt               # Bobot model dasar YOLO26n untuk pelatihan
├── core/
│   ├── camera.py            # CameraManager (Laptop + IP Webcam + fallback)
│   └── detector.py          # SpoonDefectDetector (Two-Stage YOLO26 + CLAHE + CSV)
├── models/
│   ├── best.pt              # Bobot model terlatih biner OK/NG (5,20 MB)
│   └── yolo26n.pt           # Model COCO Gatekeeper Stage 1 (5,31 MB)
├── templates/
│   └── index.html           # Web Dashboard Kiosk Mode (Tailwind CSS CDN)
├── Dataset/                 # Custom Dataset Roboflow v2 (CC BY 4.0, 131 gambar)
├── runs/                    # Artefak hasil training YOLO26 (args.yaml, results.csv)
└── docs/
    ├── Template_Laporan_PBL_IF314_AI.docx
    └── LAPORAN_PBL_REVISI.md
```

---

## Cara Menjalankan di Lokal

1. **Instalasi Dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Paket: `ultralytics>=8.3.0`, `flask==3.0.3`, `opencv-python==4.10.0.84`, `numpy==1.26.4`, `werkzeug==3.0.3`).*

2. **Menjalankan Aplikasi Web Dashboard:**
   ```bash
   python app.py
   ```
   Buka peramban dan akses `http://localhost:5000`.

3. **Melatih Ulang Model (Opsional):**
   ```bash
   python train.py
   ```
   Hasil pelatihan tersimpan di `runs/detect/spoon_qc_local` dan bobot `best.pt` disalin ke `models/best.pt`.

---

## Ringkasan Dataset & Hasil Pelatihan Model

- **Dataset (`Dataset/data.yaml`):** Roboflow v2 (`autmation-defect-detection-spoon`, lisensi `CC BY 4.0`), 2 kelas (`NG`, `OK`), total **131 gambar** (`125` *train* [55 `NG`, 70 `OK`] dan `6` *valid* [4 `NG`, 2 `OK`]).
- **Pelatihan (`runs/detect/runs/detect/spoon_qc_local/results.csv`):** Berjalan `73` epoch di CPU (`patience=25`, `imgsz=640`, `batch=8`, total waktu `2861,29` detik).
  - **Epoch Terbaik (`48` berdasarkan `mAP@0.5:0.95`):** `Precision = 97,82%`, `Recall = 100%`, `mAP@0.5 = 99,5%`, `mAP@0.5:0.95 = 91,06%`.
  - **Epoch Akhir (`73`):** `Precision = 97,74%`, `Recall = 100%`, `mAP@0.5 = 99,5%`, `mAP@0.5:0.95 = 90,14%`.

---

## Endpoint REST API (`app.py`)

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/` | Halaman utama Web Dashboard QC (`templates/index.html`) |
| `GET` | `/video_feed` | Aliran video MJPEG *real-time* dengan anotasi bounding box |
| `GET` | `/api/stats` | Statistik batch, status deteksi, riwayat 50 entri, `fps`, dan `latency_ms` |
| `GET` | `/api/cameras` | Daftar sumber kamera tersedia dan status koneksi |
| `GET` | `/api/camera_status` | Status koneksi kamera aktif untuk polling frontend |
| `POST` | `/api/set_camera` | Berpindah antara Kamera Laptop (`0`) dan IP Webcam (`ipwebcam`) |
| `POST` | `/api/set_ip_webcam` | Memperbarui URL stream IP Webcam HP dan menyimpannya ke JSON |
| `POST` | `/api/set_detector_config` | Mengubah `conf_thresh`, `two_stage`, dan `stainless_mode` secara dinamis |
| `POST` | `/api/reset` | Mereset counter statistik (`Total`, `OK`, `NG`) dan riwayat batch |
| `GET` | `/api/export_csv` | Mengunduh riwayat inspeksi dalam format berkas `.csv` |
