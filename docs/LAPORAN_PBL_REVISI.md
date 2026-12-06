# Laporan Proyek Based Learning (PBL) — Revisi & Sinkronisasi

**Kode Proyek:** `PBLIF3-MD02`  
**Judul Proyek:** Sistem Inspeksi Quality Control Otomatis Berbasis Computer Vision Menggunakan YOLO untuk Deteksi Cacat Produk Sendok  
**Mata Kuliah:** IF314 Proyek Inovasi Agile  
**Bidang:** Artificial Intelligence (AI)  
**Institusi:** Program Studi Teknik Informatika, Jurusan Teknik Informatika, Politeknik Negeri Batam (2026)

---

## IDENTITAS PROYEK

| Atribut | Keterangan |
| :--- | :--- |
| **Kode Proyek** | `PBLIF3-MD02` |
| **Judul Proyek** | Sistem Inspeksi Quality Control Otomatis Berbasis Computer Vision Menggunakan YOLO untuk Deteksi Cacat Produk Sendok |
| **Bidang** | Artificial Intelligence (AI) |
| **Klien / Pengguna** | Syam Sarosa |
| **Manajer Proyek** | Syam Sarosa |
| **Co-Manajer Proyek** | - |
| **Tim Pengembang** | 1. `3312511005` — Muhammad Farhan (Ketua: Backend, Model AI YOLO, Integrasi & GitHub Repo)<br>2. `3312511014` — M. Khairil Candra (Anggota: Frontend UI/UX, Dashboard & Pengujian) |
| **Luaran** | Aplikasi Web Dashboard Inspeksi QC Real-Time (Python, Flask, OpenCV, Tailwind CSS), Laporan PBL, Manual Book, Poster, Video Demo, Video Presentasi |
| **Repositori GitHub** | https://github.com/HanTechs/Automation-Defect-Detection-on-Spoons.git |
| **Board Proyek (GitHub Projects)** | https://github.com/users/HanTechs/projects/6 (Project `#6`) |
| **Tautan Aplikasi / Demo** | `http://localhost:5000` (deployment lokal via `app.py`) |
| **Video Demo** | `[Belum ditautkan]` |

---

## KATA PENGANTAR

Puji dan syukur penulis panjatkan ke hadirat Tuhan Yang Maha Esa atas rahmat dan karunia-Nya sehingga laporan Project Based Learning (PBL) berjudul *"Sistem Inspeksi Quality Control Otomatis Berbasis Computer Vision Menggunakan YOLO untuk Deteksi Cacat Produk Sendok"* dapat disusun dan disinkronkan dengan kondisi implementasi aktual sistem. Laporan ini disusun untuk memenuhi capaian pembelajaran mata kuliah IF314 Proyek Inovasi Agile pada Program Studi Teknik Informatika, Politeknik Negeri Batam.

Penulis menyampaikan terima kasih kepada:
1. Bapak Syam Sarosa, selaku Manajer Proyek, Klien, dan Dosen Pengampu Mata Kuliah Proyek Inovasi Agile.
2. Dosen Pengampu Mata Kuliah Pendukung PBL (Bapak Athailah, S.T., Ibu Nadya Satya Handayani, M.Kom., Ibu Hilda Widyastuti, S.T., M.T., Ibu Yeni Rokhayati, S.Si., M.Sc., Ibu Fatimatuz Zahro, dan Ibu Sri Rahayu, M.Pd.).
3. Rekan tim PBL serta keluarga atas dukungan selama pelaksanaan proyek.

Batam, 2026  
Tim Penyusun (`PBLIF3-MD02`)

---

## BAB I — PENDAHULUAN

### 1.1 Latar Belakang dan Klien

Proses pemeriksaan kualitas (*quality control* / QC) pada produk peralatan makan seperti sendok sering kali masih mengandalkan inspeksi visual manual oleh operator manusia. Berdasarkan observasi dan diskusi kebutuhan bersama klien (Syam Sarosa), inspeksi manual memiliki tiga kendala utama:
1. **Faktor Kelelahan Manusia (*Human Error*):** Pengamatan berulang dalam durasi panjang menurunkan konsistensi deteksi cacat.
2. **Subjektivitas Penilaian:** Standar kelayakan produk antar-operator dapat berbeda tanpa acuan digital yang seragam.
3. **Lambatnya Rekapitulasi Data:** Pencatatan hasil pemeriksaan pada lembaran manual menyulitkan audit produksi dan pelacakan riwayat cacat secara *real-time*.

Untuk menjawab permasalahan tersebut, proyek `PBLIF3-MD02` mengembangkan aplikasi web dashboard inspeksi QC *real-time* berbasis Computer Vision menggunakan model **YOLO26** (*Ultralytics*) dengan klasifikasi biner universal (**OK** vs **NG**) yang dijalankan di atas server backend **Python Flask** dan antarmuka **Tailwind CSS**.

### 1.2 Proses Bisnis As-Is dan To-Be

**Tabel 1.1 Perbandingan Proses As-Is dan To-Be**

| Aktivitas | As-Is (Saat Ini) | Kendala | To-Be (Dengan Solusi) | Nilai bagi Klien |
| :--- | :--- | :--- | :--- | :--- |
| **Inspeksi Produk** | Pengamatan visual manual oleh operator | Rentan *human error*, kelelahan mata, dan inkonsistensi standar | Deteksi otomatis menggunakan pipeline *Smart Hybrid Two-Stage YOLO26* via kamera laptop maupun IP Webcam HP | Penilaian lebih objektif, konsisten, dan terdokumentasi |
| **Pencatatan Data** | Pencatatan manual menggunakan kertas (*tally sheet*) | Data lambat direkap dan berisiko hilang | Pembaruan counter (`Total`, `OK`, `NG`), log riwayat 50 entri terakhir, serta fitur ekspor CSV (`/api/export_csv`) | Rekapitulasi *real-time* dan siap diaudit |
| **Waktu Operasional** | Pemeriksaan lambat dan dibatasi ketahanan fisik operator | Menghambat kapasitas inspeksi harian | Inferensi otomatis pada aliran video MJPEG `640x480` dengan target `15–30 FPS` dan latensi API `< 500 ms` | Efisiensi alur inspeksi di stasiun QC lokal |

### 1.3 Tujuan dan Ruang Lingkup

Tujuan pelaksanaan proyek `PBLIF3-MD02` adalah:
1. Menyediakan sistem deteksi cacat produk sendok otomatis berbasis Computer Vision (**YOLO26**) yang mampu mengklasifikasikan status **OK/NG** dengan tingkat akurasi validasi `mAP@0.5 >= 80%`.
2. Membangun antarmuka web dashboard berbasis **Python Flask** dan **Tailwind CSS** yang menyajikan *live stream* video MJPEG, pengalihan kamera manual, kontrol mode AI, rekapitulasi statistik *real-time*, serta ekspor log CSV dengan target kecepatan `15–30 FPS`.

**Tabel 1.2 Ruang Lingkup Proyek**

| Termasuk (Dikerjakan pada Codebase Aktual) | Tidak Termasuk |
| :--- | :--- |
| • Kurasi dataset mandiri (*custom dataset*) citra sendok biner `NG` (mencakup cacat fisik seperti bengkok/*bent* dan goresan/*scratch* yang dipetakan ke kelas universal `NG`) dan `OK` via Roboflow (`131` gambar teraugmentasi).<br>• Pelatihan model `yolo26n.pt` menghasilkan bobot `models/best.pt`.<br>• Pipeline inferensi *Smart Hybrid Two-Stage YOLO26* (Stage 1 COCO Gatekeeper `yolo26n.pt` + Stage 2 model biner `best.pt` + filter geometri sendok).<br>• Mode optimasi permukaan stainless steel (CLAHE pada kanal L ruang warna LAB) untuk mengurangi silau pantulan.<br>• Backend Flask (`app.py`), streaming MJPEG (`/video_feed`), REST API statistik, pengaturan detektor, kamera manual (Kamera Laptop `0` & IP Webcam HP), reset counter, dan ekspor CSV (`/api/export_csv`).<br>• Web dashboard responsif (`templates/index.html`) bergaya *kiosk mode*. | • Klasifikasi multi-kelas terpisah di UI/model akhir (seperti membedakan label `Bent`, `Scratch`, `Stain` secara independen—cacat fisik disatukan ke kelas `NG`).<br>• Integrasi perangkat keras PLC/aktuator konveyor pabrik pihak ketiga.<br>• Pelatihan ulang (*online training*) langsung dari halaman web pengguna akhir.<br>• Modul pengaburan wajah otomatis terpisah di dalam kode Python. |

### 1.4 Solusi Sejenis dan Teknologi

**Tabel 1.3 Perbandingan Penelitian / Implementasi Sejenis**

| Penelitian / Solusi | Model / Algoritma | Dataset | Performa | Keterbatasan |
| :--- | :--- | :--- | :--- | :--- |
| Wang & Chen (2023) — *Real-Time Quality Inspection of Metallic Cutlery Surfaces Using Deep Learning* | YOLOv7 | Dataset privat permukaan alat makan logam | `mAP@0.5 = 87,1%`, `22 FPS` | Kurang optimal pada goresan halus saat pencahayaan ruangan berfluktuasi |
| Kumar & Patel (2023) — *Automated Cutlery Defect Detection in Manufacturing Lines* | YOLOv5 | Citra produk sendok dan garpu stainless steel | `mAP@0.5 = 83,5%`, `18 FPS` | Belum menyediakan web dashboard interaktif *real-time* bagi operator |
| Tan et al. (2024) — *Vision-Based Surface Quality Assessment for Stainless Steel Tableware* | YOLOv8 | Dataset mandiri cacat gores dan bengkok pada sendok | `mAP@0.5 = 86,0%` | Membutuhkan spesifikasi perangkat komputasi server yang tinggi |
| **Proyek Ini (`PBLIF3-MD02`, 2026)** | **YOLO26n (`yolo26n.pt` + Two-Stage COCO Gatekeeper)** | **Custom Dataset Roboflow v2 (`131` gambar: `125` train, `6` valid)** | **Validasi model `mAP@0.5 = 99,5%` (`mAP@0.5:0.95 = 91,06%` pada epoch terbaik 48); target runtime `15–30 FPS` *(benchmark live belum diukur terpisah)*** | **Fokus validasi lokal (`localhost:5000`), jumlah data validasi terbatas (`6` gambar) dan belum memiliki split `test/` terpisah di lokal** |

**Uraian Posisi dan Keunggulan Solusi Tim:**  
Dibandingkan penelitian sebelumnya yang berfokus pada metrik pelatihan offline atau belum menyediakan antarmuka operasional ringan bagi operator, solusi `PBLIF3-MD02` menghadirkan alur *end-to-end* berbasis lokal: mulai dari kurasi *custom dataset* Roboflow, pipeline *Smart Hybrid Two-Stage YOLO26* (menekan deteksi palsu benda non-sendok sekaligus menjaga sensitivitas kelas cacat `NG`), optimasi pantulan logam stainless steel (`CLAHE LAB`), switcher kamera manual (Kamera Laptop & IP Webcam HP), hingga dashboard web Tailwind CSS dengan ekspor riwayat CSV.

**Tabel 1.4 Teknologi yang Digunakan (Terverifikasi dari `requirements.txt` dan Codebase)**

| Teknologi | Versi Aktual | Peran dalam Solusi | Alasan Pemilihan | Dipelajari Mandiri? |
| :--- | :--- | :--- | :--- | :--- |
| **Python** | `3.11.9` (`.venv`) / `3.13` (`__pycache__`) | Bahasa pemrograman utama backend, training, dan inferensi AI | Ekosistem CV/ML lengkap dan stabil di Windows | Ya |
| **Ultralytics YOLO** | `>= 8.3.0` (model `yolo26n.pt` & `best.pt`) | Engine AI Stage 1 (COCO cutlery gatekeeper) dan Stage 2 (klasifikasi biner `OK`/`NG`) | Ringan (`~5,2–5,3 MB`) dan mendukung inferensi CPU maupun CUDA | Ya |
| **OpenCV (`opencv-python`)** | `4.10.0.84` | Penangkapan kamera (`CAP_DSHOW`/HTTP MJPEG), CLAHE LAB anti-glare, anotasi bounding box, dan encoding JPEG | Standar industri untuk pemrosesan video *real-time* | Ya |
| **Flask & Werkzeug** | `flask==3.0.3`, `werkzeug==3.0.3` | Web server lokal (`threaded=True`), streaming MJPEG `/video_feed`, dan penyedia REST API JSON/CSV | Ringan dan mudah diintegrasikan dengan generator streaming Python | Ya |
| **NumPy** | `1.26.4` | Operasi array citra, perhitungan rata-rata kanal warna (deteksi frame kosong/hijau), dan kanvas fallback kamera | Kompatibel penuh dengan OpenCV | Ya |
| **Tailwind CSS & Font Awesome** | CDN (Tailwind CSS + Font Awesome `6.4.0`) | Antarmuka web dashboard *kiosk mode* kontras tinggi | Pembangunan UI responsif cepat tanpa proses build Node.js | Ya |

### 1.5 Etika, Legal, Keselamatan, dan Dampak

**Tabel 1.5 Identifikasi Isu dan Mitigasi**

| Isu | Risiko | Mitigasi dalam Solusi Aktual | Bukti / Status |
| :--- | :--- | :--- | :--- |
| **Privasi dan Data Operator** | Kamera menangkap area di luar zona inspeksi (wajah/aktivitas pekerja) | Kamera diarahkan khusus ke area meja/konveyor sendok; sistem hanya memproses frame di memori untuk streaming MJPEG dan **tidak menyimpan rekaman video secara permanen** ke disk | Implementasi `core/camera.py` & `app.py` (hanya menyimpan riwayat teks CSV opsional; belum ada modul deteksi/blur wajah otomatis di kode) |
| **Ketergantungan Keputusan AI (*Model Bias*)** | Operator mempercayai keputusan sistem secara membabi buta saat terjadi *false positive/negative* | Menampilkan *confidence score* (%), label warna kontras (`#10B981` OK vs `#EF4444` NG), serta toggle `Smart Hybrid AI` & `Stainless Mode` untuk adaptasi pencahayaan | Implementasi `core/detector.py` & `templates/index.html` |
| **Lisensi Dataset & Pustaka** | Pelanggaran hak cipta dataset/kode | Dataset Roboflow berlisensi `CC BY 4.0`, kode menggunakan lisensi `MIT`/standar repo GitHub | `Dataset/data.yaml`, `LICENSE` pada repo GitHub |
| **Keselamatan Kerja & Ergonomi** | Penempatan laptop, kabel, dan kamera HP mengganggu alur meja kerja | Penggunaan dudukan kamera ringkas dan opsi koneksi nirkabel **IP Webcam** via Wi-Fi | `core/camera.py` & `camera_config.json` |

**Dampak Sosial dan Kontribusi SDGs:** Mendukung **SDGs No. 9** (*Industri, Inovasi, dan Infrastruktur*) dan **SDGs No. 8** (*Pekerjaan Layak dan Pertumbuhan Ekonomi*) melalui modernisasi proses inspeksi QC skala UMKM/manufaktur lokal guna mengurangi beban visual monoton operator dan meningkatkan transparansi data kualitas produksi.

---

## BAB II — PERENCANAAN AGILE (SPRINT 0)

Perencanaan proyek diselaraskan menggunakan kerangka kerja **3 Sprint Utama** agar selaras dengan eksekusi teknis dan pelaporan kemajuan.

### 2.1 Tim Scrum dan Kesepakatan Kerja

**Tabel 2.1 Peran Tim per Sprint (Sprint 0 + 3 Sprint Eksekusi)**

| Nama / NIM | Sprint 0 (Perencanaan & Desain) | Sprint 1 | Sprint 2 | Sprint 3 | Fokus Teknis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Muhammad Farhan** (`3312511005`) | PO / Arsitek Sistem | PO | Developer | SM | Backend Flask, AI Model YOLO26 (`train.py`, `core/detector.py`), Integrasi Kamera, & GitHub |
| **M. Khairil Candra** (`3312511014`) | SM / Desainer UI/UX | SM | PO | Developer | Frontend UI/UX (`templates/index.html`), Dashboard, & Pengujian |

**Kesepakatan Kerja Tim:**
* **Standup:** Dilakukan rutin (Sabtu & Minggu pukul 19:30 WIB, maks. 15 menit) melalui WhatsApp/Google Meet.
* **Papan Kerja:** GitHub Projects `#6` (`Backlog` → `To Do` → `In Progress` → `Done`), dengan batas WIP maksimal 2 kartu per anggota.
* **Pengelolaan Kode:** Perubahan fitur dikelola melalui branch fitur dan *Pull Request* di repositori GitHub resmi `HanTechs/Automation-Defect-Detection-on-Spoons`.

### 2.2 Product Backlog

**Tabel 2.2 Product Backlog Prioritas (Konsolidasi 3 Sprint)**

| ID | User Story / Enabler | Acceptance Criteria (Ringkas) | Prioritas | SP | Sprint |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **EN-01** | Enabler: Perancangan arsitektur sistem & kurasi *custom dataset* citra sendok `OK` dan `NG`. | Given sampel citra sendok normal & cacat, When anotasi biner (`0: NG`, `1: OK`) dan augmentasi Roboflow selesai, Then dataset siap pakai pada `Dataset/` dengan `data.yaml`. | Must | 8 | 1 |
| **EN-02** | Enabler: Pelatihan dan evaluasi model deteksi objek YOLO26 (`yolo26n.pt` → `best.pt`). | Given dataset terkurasi, When `train.py` dijalankan, Then `models/best.pt` terbentuk dengan metrik validasi `mAP@0.5 >= 80%`. | Must | 8 | 1 |
| **US-01** | Sebagai operator, saya ingin melihat *live stream* video kamera di web dashboard dan mengganti sumber kamera secara manual, agar inspeksi dapat dipantau fleksibel. | Given server Flask aktif, When dashboard dibuka, Then aliran `/video_feed` tampil dan operator dapat beralih antara Kamera Laptop (`0`) dan IP Webcam HP tanpa crash. | Must | 8 | 2 |
| **US-02** | Sebagai operator, saya ingin sistem mendeteksi dan mengklasifikasikan sendok (`OK` / `NG`) secara *real-time* beserta filter benda non-sendok, agar produk cacat segera teridentifikasi. | Given sendok berada di area kamera, When pipeline *Two-Stage YOLO26* memproses frame, Then bounding box, label (`OK`/`NG`), dan confidence score tampil serta objek asing ditolak. | Must | 8 | 2 |
| **US-03** | Sebagai operator, saya ingin melihat pembaruan statistik jumlah produk (`Total`, `OK`, `NG`) dan log riwayat secara otomatis, agar rekap batch akurat. | Given produk terkonfirmasi stabil (streak 3 frame + cooldown 1 dtk), When inspeksi berjalan, Then kartu status, counter, dan tabel log terbaru otomatis terbarui. | Must | 5 | 2 |
| **US-04** | Sebagai operator, saya ingin menekan tombol Reset Counter dengan konfirmasi, agar statistik kembali ke nol saat pergantian batch. | Given operator berada di dashboard, When tombol Reset ditekan dan dikonfirmasi di modal, Then `POST /api/reset` mengembalikan counter dan riwayat ke kosong. | Should | 3 | 2 |
| **EN-03** | Enabler: Penguatan kualitas deteksi (anti-glare CLAHE untuk stainless steel, threshold adaptif `NG`, serta fallback & auto-reconnect kamera). | Given kondisi pencahayaan memantul atau kamera HP terputus, When mode `Stainless` aktif atau stream putus, Then gambar dinormalisasi CLAHE dan fallback `KAMERA STANDBY` tampil tanpa hang. | Must | 5 | 3 |
| **US-05** | Sebagai operator/supervisor, saya ingin mengekspor riwayat log inspeksi ke berkas CSV, agar data cacat mudah dilaporkan per shift. | Given terdapat riwayat inspeksi pada sesi berjalan, When tombol `Ekspor CSV` diklik, Then `/api/export_csv` mengunduh berkas `.csv` berkolom `No, Waktu, Status, Confidence Score`. | Should | 5 | 3 |
| **EN-04** | Enabler: Pengujian akhir sistem, sinkronisasi dokumentasi laporan PBL, & kesiapan deployment lokal `v3.0`. | Given seluruh fitur terintegrasi, When audit codebase, sinkronisasi papan kerja `#6`, dan laporan revisi selesai, Then paket rilis `v3.0` siap didemokan. | Must | 3 | 3 |

*Catatan Sinkronisasi Papan Kerja:* Pada GitHub Project Board `#6`, ke-9 item backlog Sprint 1–3 (`53` SP) dipecah lebih lanjut menjadi `15` kartu tugas granular (`#1`–`#9`, `#15`–`#20`), ditambah `5` kartu perencanaan Sprint 0 (`#10`–`#14`, `10` SP).

**Tabel 2.3 Kebutuhan Non-Fungsional**

| ID | Kebutuhan | Cara Verifikasi |
| :--- | :--- | :--- |
| **NFR-01** | **Performa & Latensi:** Aliran video real-time target `15–30 FPS` dan respons REST API `< 500 ms`. | Pengukuran `fps` dan `latency_ms` pada `SpoonDefectDetector` (`/api/stats`) serta uji respons endpoint. |
| **NFR-02** | **Akurasi Deteksi:** Model YOLO mencapai `mAP@0.5 >= 80%`. | Evaluasi hasil pelatihan pada `runs/detect/runs/detect/spoon_qc_local/results.csv` dan pengujian sampel fisik. |
| **NFR-03** | **Usability:** Antarmuka web dashboard *kiosk mode* berkontras tinggi agar status `OK`/`NG` mudah terbaca dari jarak stasiun inspeksi. | Inspeksi UI/UX `templates/index.html` dan uji penerimaan operator. |
| **NFR-04** | **Keandalan Lokal:** Server Flask (`threaded=True`) berjalan stabil pada `localhost:5000` dengan penanganan putus koneksi kamera. | Uji pergantian kamera berulang dan pemutusan IP Webcam di `core/camera.py`. |

### 2.3 Definition of Ready dan Definition of Done

* **Definition of Ready (DoR):** Story memiliki *acceptance criteria* terukur, estimasi Story Point (SP), kejelasan PIC, dan dependensi teknis terpenuhi.
* **Definition of Done (DoD):**
  1. Seluruh *acceptance criteria* terverifikasi pada implementasi kode aktual.
  2. Kode terstruktur rapi sesuai kesepakatan modul (`app.py`, `core/`, `templates/`) dan diuji bebas error kritis.
  3. Eksperimen model tercatat (dataset, hyperparameter di `args.yaml`, metrik di `results.csv`, dan bobot `models/best.pt`).
  4. Skrip `train.py` dan aplikasi `app.py` dapat dijalankan ulang dari lingkungan lokal.
  5. Dokumentasi (`docs/LAPORAN_PBL_REVISI.md`, `README.md`) dan kartu GitHub Project `#6` mutakhir.

### 2.4 Rencana Rilis

**Tabel 2.4 Rencana Rilis per Sprint (Sprint 0 + 3 Sprint Eksekusi)**

| Sprint | Periode | Sprint Goal | Target Rilis | Story / Artefak |
| :---: | :--- | :--- | :---: | :--- |
| **Sprint 0** | Pra-Eksekusi | Perencanaan Agile (Tim Scrum, Product Backlog, DoR/DoD, Rencana Rilis) dan Desain Solusi (Arsitektur Two-Stage YOLO26, Kartu Dataset, Wireframe Dashboard, Strategi Git). | `v0.1` (Dokumen Perencanaan & Desain) | `S0-01`, `S0-02` (`BAB II` & `BAB III`) |
| **Sprint 1** | Tahap Awal | Perancangan arsitektur sistem, kurasi *custom dataset* sendok (`OK`/`NG`), dan pelatihan model baseline `YOLO26` hingga mencapai target `mAP@0.5 >= 80%`. | `v0.8` (Dataset & Model AI Baseline) | `EN-01`, `EN-02` |
| **Sprint 2** | Tahap Inti | Pengembangan backend Flask, pipeline *Smart Hybrid Two-Stage YOLO26*, web dashboard real-time, serta integrasi kamera laptop dan IP Webcam HP. | `v2.0` (MVP Terintegrasi) | `US-01`, `US-02`, `US-03`, `US-04` |
| **Sprint 3** | Tahap Penguatan | Penguatan kualitas deteksi permukaan stainless steel (CLAHE), stabilitas koneksi kamera, ekspor log CSV, pengujian akhir, dan sinkronisasi dokumentasi/board untuk deployment lokal. | `v3.0` (Rilis Final Lokal) | `EN-03`, `US-05`, `EN-04` |

---

## BAB III — DESAIN SOLUSI

### 3.1 Arsitektur Sistem

Sistem dibangun dengan arsitektur dua tahap (*offline training* dan *real-time inference*):

1. **Tahap Offline (Pelatihan Model — `train.py`):**
   * Kurasi citra sendok kondisi normal (`OK`) dan cacat (`NG`) di Roboflow (`640x640` + augmentasi 5x).
   * Pelatihan model dasar `yolo26n.pt` menggunakan `Ultralytics` (`train.py`) di CPU dengan `epochs=150`, `patience=25`, `batch=8`, `imgsz=640`, dan penyalinan otomatis bobot terbaik ke `models/best.pt`.

2. **Tahap Real-Time Inference (`app.py`, `core/camera.py`, `core/detector.py`, `templates/index.html`):**
   * **Akuisisi Video (`CameraManager`):** Thread daemon non-blocking mengambil frame dari Kamera Laptop (indeks `0`) atau IP Webcam HP (`camera_config.json`), melakukan pengecekan port cepat (`is_ip_reachable`), menormalisasi ukuran ke `640x480`, dan menyediakan kanvas fallback `KAMERA STANDBY` bila offline.
   * **Pra-pemrosesan Stainless (`preprocess_stainless_steel`):** Apabila `stainless_mode=True`, frame dikonversi ke ruang warna `LAB` lalu diterapkan CLAHE (`clipLimit=1.3, tileGridSize=(8,8)`) pada kanal `L` untuk menekan pantulan cahaya berlebih pada logam.
   * **Smart Hybrid Two-Stage YOLO26 (`SpoonDefectDetector`):**
     * **Stage 1 (COCO Gatekeeper):** `models/yolo26n.pt` mendeteksi kelas alat makan COCO (`{42: fork, 43: knife, 44: spoon}`) dengan `coco_conf=0.20` serta validasi geometri (`_is_valid_spoon_geometry`: luas `>= 1500` px², rasio aspek `1.5–9.0`).
     * **Stage 2 (Detektor Biner OK/NG):** `models/best.pt` melakukan inferensi awal (`min_infer_conf <= 0.20`), lalu menerapkan threshold adaptif: `ng_conf_thresh=0.25` untuk kelas `NG` dan `conf_thresh=0.40` (setelan `app.py`) untuk kelas `OK`. Kelas `OK` wajib lolos validasi IoU COCO (`max_iou >= 0.20`, atau `conf >= 0.55` jika COCO kosong) agar objek non-sendok seperti meja/tangan tidak salah terhitung `OK`, sedangkan kelas `NG` tetap diloloskan agar sendok bengkok parah tetap tertangkap.
   * **Keputusan & Stabilisasi:** Prioritas diberikan kepada status `NG` apabila terdeteksi (`max_ng_conf >= max_ok_conf` atau `>= 0.35`). Penghitungan statistik baru bertambah setelah **3 frame berurutan** (*streak*) konsisten dengan `cooldown_period = 1.0` detik, lalu status dikunci selama sendok masih berada di frame hingga timeout `standby_timeout = 1.0` detik.
   * **Penyajian Web Dashboard:** Server Flask menyalurkan stream MJPEG di `/video_feed` dan metrik JSON di `/api/stats` setiap `1000 ms` ke antarmuka `templates/index.html`.

```mermaid
flowchart LR
    CAM["CameraManager (Laptop 0 / IP Webcam)"] --> CLAHE["CLAHE LAB Anti-Glare (Opsional)"]
    CLAHE --> S1["Stage 1: COCO Gatekeeper (yolo26n.pt)"]
    CLAHE --> S2["Stage 2: Model Biner OK/NG (best.pt)"]
    S1 --> VALID["Validasi Geometri + IoU COCO (Khusus OK)"]
    S2 --> VALID
    VALID --> STREAK["Streak 3 Frame + Cooldown 1s"]
    STREAK --> FLASK["Server Flask (app.py: /video_feed & /api/stats)"]
    FLASK --> UI["Web Dashboard (templates/index.html) + Ekspor CSV"]
```

**Alur Kerja Operasional Sistem (6 Tahapan):**
1. **Inisialisasi Sistem (`app.py`):** Server Flask dijalankan pada port `5000`, memuat `CameraManager` (default indeks `0`) dan `SpoonDefectDetector` (`two_stage=True`, `stainless_mode=True`).
2. **Tangkapan Citra Kamera (`core/camera.py`):** Worker thread membaca frame secara non-blocking dari Kamera Laptop atau IP Webcam HP (`camera_config.json`), menormalisasi ke `640x480`, atau menampilkan fallback `KAMERA STANDBY`.
3. **Pra-Pemrosesan & Inferensi Two-Stage (`core/detector.py`):** Frame diproses CLAHE (bila `stainless_mode` aktif), diverifikasi objek alat makan via `models/yolo26n.pt` (Stage 1), lalu diklasifikasikan ke status `OK` atau `NG` oleh `models/best.pt` (Stage 2).
4. **Visualisasi Penandaan Anomali:** Sistem menggambar bounding box modern (Emerald `#10B981` untuk `OK`, Crimson `#EF4444` untuk `NG`) beserta label dan persentase confidence score.
5. **Transmisi Stream & API:** Server menyalurkan video MJPEG melalui `/video_feed` dan statistik JSON melalui `/api/stats`.
6. **Pembaruan Dashboard & Tindakan Operator:** Antarmuka `templates/index.html` memperbarui kartu status, counter (`Total`, `OK`, `NG`), serta tabel riwayat, serta menyediakan tombol ganti kamera, toggle mode AI/Stainless, Reset Counter (`/api/reset`), dan Ekspor CSV (`/api/export_csv`).

### 3.2 Desain Data (Kartu Dataset)

**Tabel 3.1 Kartu Dataset (Berdasarkan `Dataset/data.yaml` dan `Dataset/README.roboflow.txt`)**

| Atribut | Isi Aktual |
| :--- | :--- |
| **Nama & Sumber Proyek Dataset** | `Autmation Defect Detection Spoon` (v2) di Roboflow (`muhammad-farhan-s-workspace/autmation-defect-detection-spoon`), diambil mandiri dari sampel fisik sendok, diekspor 29 November 2026 |
| **Lisensi** | `CC BY 4.0` |
| **Jumlah Data dan Kelas** | Total **131 gambar** (131 berkas label YOLO) dengan **2 kelas**: `0: NG` dan `1: OK` |
| **Distribusi Aktual di Workspace** | • **Train:** `125` gambar (`0/NG` = 55 anotasi, `1/OK` = 70 anotasi)<br>• **Valid:** `6` gambar (`0/NG` = 4 anotasi, `1/OK` = 2 anotasi)<br>• **Test:** `0` gambar (path `test: ../test/images` tercantum di `data.yaml`, namun direktori `Dataset/test/` belum tersedia di lokal) |
| **Pra-Pemrosesan & Augmentasi** | Auto-orientasi EXIF, resize `640x640` (*Fit white edges*), serta 5 versi augmentasi per gambar sumber (flip horizontal 50%, flip vertikal 50%, rotasi 90° acak, rotasi `-15°..+15°`, kecerahan `-15%..+15%`) |
| **Isu Privasi / Bias** | Citra hanya merekam objek sendok di permukaan latar inspeksi tanpa identitas manusia; keterbatasan jumlah sampel validasi (`6` gambar) berpotensi membuat skor validasi terlalu optimistis terhadap kondisi lapangan nyata |

### 3.3 Desain Model dan Rencana Eksperimen

**Tabel 3.2 Rencana Eksperimen per Sprint (3 Sprint)**

| Sprint | Fokus Eksperimen | Target Metrik |
| :---: | :--- | :--- |
| **Sprint 1** | Kurasi dataset biner `OK`/`NG` (`Dataset/`), konfigurasi training `yolo26n.pt` pada `train.py` (`mosaic=0.0`, `mixup=0.0`, `patience=25`), dan evaluasi metrik validasi di `runs/`. | Dataset teranotasi (`131` citra) dan `mAP@0.5 >= 80%` pada `best.pt` |
| **Sprint 2** | Pengujian pipeline *Smart Hybrid Two-Stage YOLO26* (Stage 1 COCO + Stage 2 `best.pt`), validasi filter geometri & IoU terhadap benda asing, serta integrasi API Flask `/video_feed` & `/api/stats`. | False alarm `OK` pada objek non-sendok ditekan; API responsif `< 500 ms` |
| **Sprint 3** | Pengujian mode *Stainless Steel* (CLAHE LAB) untuk mengurangi silau pantulan, verifikasi ekspor CSV, serta evaluasi ketahanan koneksi Kamera Laptop & IP Webcam HP. | Stabilitas inspeksi pencahayaan pantul & kelengkapan fitur `v3.0` |

### 3.4 Desain Antarmuka Aplikasi

Antarmuka (`templates/index.html`) mengusung tata letak *Kiosk Mode* tema gelap (`bg-slate-900`) dengan dua area utama pada baris atas (2 kolom *Live Camera Stream* + toolbar pemilih kamera, tombol rescan, tombol panduan IP Webcam, badge FPS, serta toggle `Smart Hybrid AI` & `Stainless: ON`; 1 kolom kartu *Status Kualifikasi Produk* + counter `TOTAL`, `OK`, `NG` + tombol *Reset Counter* dengan modal konfirmasi) dan tabel *Riwayat Deteksi Real-Time* (10 entri terbaru + tombol *Ekspor CSV*) pada bagian bawah.

### 3.5 Strategi Git dan Konvensi Kode

**Tabel 3.3 Kesepakatan Pengelolaan Kode (Disesuaikan dengan Codebase Aktual)**

| Aspek | Kesepakatan & Kondisi Aktual |
| :--- | :--- |
| **Struktur Repositori** | Modular: `app.py` (entrypoint Flask & REST API), `core/camera.py`, `core/detector.py`, `templates/index.html`, `train.py`, `models/`, `Dataset/`, `runs/`, `docs/`, `requirements.txt`, dan `.gitignore`. |
| **Data, Model, & Rahasia** | Sesuai `.gitignore`, bobot model `models/*.pt` dan output `runs/` dikecualikan dari commit Git agar ukuran repositori tetap ringan. |
| **Reprodusibilitas** | Parameter training tersimpan otomatis di `runs/detect/runs/detect/spoon_qc_local/args.yaml` dan dependensi tercatat pada `requirements.txt`. |
| **Konvensi & Percabangan** | Penamaan fungsi/kelas deskriptif dengan docstring berbahasa Indonesia; target alur kolaborasi menggunakan feature branch dan PR menuju `main` (catatan audit: repositori lokal saat ini belum diinisialisasi `.git`). |

### 3.6 Catatan Perubahan Desain

**Tabel 3.4 Riwayat Perubahan Desain**

| Komponen Desain | Desain Awal (Rencana) | Desain Revisi (Implementasi Akhir) | Alasan Perubahan |
| :--- | :--- | :--- | :--- |
| **Pipeline Deteksi AI** | Single-stage detektor cacat multi-kelas (`Bent`, `Scratch`, `Stain`) langsung dari satu model. | **Smart Hybrid Two-Stage YOLO26** (`yolo26n.pt` COCO Gatekeeper + `best.pt` biner `NG`/`OK` + filter rasio aspek `1.5–9.0` + threshold adaptif `NG=0.25`). | Mencegah benda asing (tangan/meja) terdeteksi sebagai sendok `OK` sekaligus menjaga sensitivitas deteksi sendok bengkok/cacat (`NG`). |
| **Pra-pemrosesan Citra** | Tanpa pra-pemrosesan adaptif pantulan logam. | Penambahan toggle **Stainless Mode (CLAHE LAB)** di `core/detector.py` dan dashboard. | Mengatasi *glare* (silau cahaya lampu) pada permukaan sendok stainless steel. |
| **Manajemen Kamera** | Auto-switch kamera dengan aplikasi Iriun Webcam. | Pemilihan kamera **manual** antara Kamera Laptop (`0`) dan **IP Webcam (HP)** via URL HTTP/MJPEG persisten di `camera_config.json` + fallback grafis `KAMERA STANDBY`. | Menjawab umpan balik klien untuk kontrol manual dan mencegah thread hang (`socket` pre-check 1,2 detik + auto-reconnect). |
| **Pelaporan Data Log** | Hanya tampilan tabel riwayat di layar web. | Penambahan endpoint `/api/export_csv` dan tombol **Ekspor CSV** (`US-05`). | Memenuhi permintaan klien agar operator dapat mengunduh rekap cacat per shift. |

---

## BAB IV — PELAKSANAAN SPRINT

### 4.1 Sprint 1: Perancangan Arsitektur, Kurasi Custom Dataset (`OK`/`NG`), dan Pelatihan Model Baseline (`EN-01`, `EN-02`)

**Sprint Goal:** Menghasilkan arsitektur sistem modular, dataset beranotasi biner `OK`/`NG` di Roboflow, serta model deteksi objek `YOLO26` (`models/best.pt`) dengan `mAP@0.5 >= 80%`.

#### 4.1.1 Sprint Planning

**Tabel 4.1 Sprint Backlog Sprint 1**

| ID | User Story / Enabler | PIC | SP | Status Akhir |
| :--- | :--- | :--- | :---: | :---: |
| `EN-01` | Perancangan arsitektur sistem modular dan kurasi *custom dataset* sendok (`0: NG`, `1: OK`) di Roboflow. | Muhammad Farhan & M. Khairil Candra | 8 | Done |
| `EN-02` | Pelatihan dan evaluasi model deteksi objek `yolo26n.pt` via `train.py` menghasilkan `models/best.pt`. | Muhammad Farhan | 8 | Done |

#### 4.1.2 Pelaksanaan dan Pemantauan

**Tabel 4.2 Hambatan Selama Sprint 1**

| Hambatan | Penyelesaian | Status |
| :--- | :--- | :---: |
| Keterbatasan jumlah sampel mentah dan risiko *overfitting* pada dataset hasil augmentasi Roboflow jika diaugmentasi ganda saat training. | Menonaktifkan augmentasi internal YOLO yang bertumpuk (`mosaic=0.0`, `mixup=0.0`, `degrees=0.0`, `fliplr=0.0`, `flipud=0.0`) di `train.py`. | Selesai |
| Proses training dijalankan di CPU lokal Windows sehingga berpotensi memicu error *multiprocessing* DataLoader. | Menetapkan `workers=0`, `batch=8`, dan `patience=25` di `train.py`. | Selesai |

#### 4.1.3 Increment yang Dihasilkan

* **Dataset Roboflow v2 (`Dataset/`):** `131` citra `640x640` (`125` train, `6` valid) dengan 2 kelas `['NG', 'OK']`.
* **Skrip Pelatihan (`train.py`) & Bobot Model (`models/best.pt`):** Ukuran `5.456.581` byte (`5,20 MB`), otomatis disalin dari `runs/detect/runs/detect/spoon_qc_local/weights/best.pt`.

```python
# Cuplikan konfigurasi aktual pelatihan model YOLO26 (train.py, baris 12-49)
model = YOLO("yolo26n.pt")
results = model.train(
    data=os.path.abspath("Dataset/data.yaml"),
    epochs=150, patience=25, imgsz=640, batch=8,
    device=device_target, workers=0, optimizer="auto",
    lr0=0.01, lrf=0.01, project="runs/detect", name="spoon_qc_local",
    exist_ok=True, mosaic=0.0, mixup=0.0, hsv_h=0.0, hsv_s=0.1,
    hsv_v=0.15, degrees=0.0, scale=0.2, fliplr=0.0, flipud=0.0,
)
```

#### 4.1.4 Pengujian Penerimaan

Berdasarkan log pelatihan aktual pada `runs/detect/runs/detect/spoon_qc_local/results.csv`:

**Tabel 4.3 Hasil Metrik Pelatihan & Validasi Aktual (`spoon_qc_local`)**

| Titik Evaluasi | Epoch | Waktu Kumulatif | Precision (B) | Recall (B) | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model Terbaik (`mAP50-95` tertinggi)** | `48` | `1891,82 s` (~31,5 mnt) | `0.97818` (97,82%) | `1.000` (100%) | `0.995` (99,5%) | `0.91063` (91,06%) |
| **Akhir Pelatihan (Early Stopping)** | `73` | `2861,29 s` (~47,7 mnt) | `0.97743` (97,74%) | `1.000` (100%) | `0.995` (99,5%) | `0.90138` (90,14%) |

*Catatan Audit Data:* Angka di atas berasal langsung dari evaluasi validasi otomatis Ultralytics terhadap `6` gambar di `Dataset/valid/`. Evaluasi pada dataset uji terpisah (*test set* di luar train/valid) belum dilakukan karena folder `Dataset/test/` belum tersedia di lokal.

#### 4.1.5 Sprint Review

Model baseline `models/best.pt` memenuhi kriteria penerimaan `mAP@0.5 >= 80%` pada data validasi. Hasil review internal mencatat bahwa pengujian kamera langsung membutuhkan penyaring objek non-sendok (agar latar meja atau tangan pekerja tidak memicu deteksi palsu `OK`).

#### 4.1.6 Sprint Retrospective

* **Stop:** Mengandalkan deteksi *single-stage* tanpa filter konteks peralatan makan.
* **Start:** Merancang arsitektur *Two-Stage* dengan COCO Gatekeeper untuk validasi objek sebelum diklasifikasikan.
* **Continue:** Menyimpan seluruh konfigurasi eksperimen pelatihan secara otomatis di `args.yaml` dan `results.csv`.

#### 4.1.7 Bukti Kolaborasi Kode

* Kartu Sprint 1 telah tercatat granular pada GitHub Issues & Project Board `#6`: `#1` (`[PBL-S1-01]`), `#15` (`[PBL-S1-02]`), `#2` (`[PBL-S1-03]`), dan `#16` (`[PBL-S1-04]`), seluruhnya berstatus `CLOSED` / `Done` (total `16` SP).
* Pada saat audit kode lokal, direktori kerja belum memiliki folder `.git` dan repositori remote `HanTechs/Automation-Defect-Detection-on-Spoons` baru berisi 1 commit awal (`0771b5a` — `Initial commit` oleh Muhammad Farhan pada `2026-12-06T11:20:34Z`). Riwayat commit dan PR kode Sprint 1 belum di-push ke GitHub.

---

### 4.2 Sprint 2: Pengembangan Backend Flask, Smart Hybrid Two-Stage YOLO26, Web Dashboard, & Integrasi Kamera (`US-01` – `US-04`)

**Sprint Goal:** Mengintegrasikan model `best.pt` dan `yolo26n.pt` ke server backend Python Flask dan antarmuka Web Dashboard Kiosk Mode secara *real-time* beserta switcher kamera manual dan manajemen statistik batch.

#### 4.2.1 Sprint Planning

**Tabel 4.4 Sprint Backlog Sprint 2**

| ID | User Story | PIC | SP | Status Akhir |
| :--- | :--- | :--- | :---: | :---: |
| `US-01` | Live streaming MJPEG (`/video_feed`) dan switcher manual Kamera Laptop / IP Webcam HP. | Muhammad Farhan | 8 | Done |
| `US-02` | Klasifikasi biner `OK`/`NG` berbasis *Smart Hybrid Two-Stage YOLO26* dengan filter benda asing. | Muhammad Farhan | 8 | Done |
| `US-03` | Pembaruan statistik batch (`Total`, `OK`, `NG`) dan tabel log riwayat otomatis di dashboard. | M. Khairil Candra | 5 | Done |
| `US-04` | Tombol dan modal konfirmasi Reset Counter statistik batch (`/api/reset`). | M. Khairil Candra | 3 | Done |

#### 4.2.2 Pelaksanaan dan Pemantauan

**Tabel 4.5 Hambatan Selama Sprint 2**

| Hambatan | Penyelesaian | Status |
| :--- | :--- | :---: |
| Objek non-sendok (seperti tangan atau latar meja) kadang memicu prediksi `OK` dari model kustom. | Menerapkan Stage 1 COCO Gatekeeper (`COCO_CUTLERY_IDS = {42, 43, 44}`), filter rasio aspek `1.5–9.0`, serta syarat IoU COCO `>= 0.20` khusus kelas `OK` pada `core/detector.py`. | Selesai |
| Koneksi IP Webcam yang mati dapat membuat `cv2.VideoCapture` memblokir thread Flask hingga puluhan detik. | Menambahkan `is_ip_reachable()` berbasis `socket.create_connection(..., timeout=1.2)` dan thread capture non-blocking di `core/camera.py`. | Selesai |
| Penghitungan statistik melonjak berkali-kali untuk satu sendok yang sama. | Menambahkan konfirmasi streak 3 frame, `cooldown_period = 1.0` dtk, serta penguncian status `is_current_counted` selama sendok masih di frame. | Selesai |

#### 4.2.3 Increment yang Dihasilkan

* **Backend Server (`app.py`):** Routing `/` dan `/video_feed`, serta REST API `/api/stats`, `/api/cameras`, `/api/camera_status`, `/api/set_camera`, `/api/set_ip_webcam`, `/api/set_detector_config`, `/api/reset`.
* **Modul Detektor (`core/detector.py`):** Implementasi *Smart Hybrid Two-Stage YOLO26* dan statistik thread-safe.
* **Modul Kamera (`core/camera.py`):** Dukungan Kamera Laptop (`0`) dan IP Webcam HP dengan persistensi URL di `camera_config.json`.
* **Frontend Dashboard (`templates/index.html`):** Layout responsif Tailwind CSS dengan polling `/api/stats` dan `/api/camera_status` setiap 1 detik.

```python
# Cuplikan logika validasi Two-Stage & keputusan biner (core/detector.py, baris 236-284)
is_ng = (cls_id == self.ng_class_id)
required_conf = self.ng_conf_thresh if is_ng else self.conf_thresh
if conf < required_conf:
    continue

# Validasi COCO hanya memfilter kelas OK; kelas NG lolos langsung
if self.two_stage and not is_ng:
    if len(coco_boxes_list) > 0:
        max_iou = max(self._compute_iou(xyxy, cbox) for cbox in coco_boxes_list)
        if max_iou < 0.20:
            continue
    elif conf < 0.55:
        continue
```

#### 4.2.4 Pengujian Penerimaan (UAT Sprint 2)

**Tabel 4.6 Matriks Verifikasi Kode & Skenario UAT Sprint 2**

| ID Uji | Story | Skenario | Mekanisme di Codebase | Status Verifikasi |
| :--- | :--- | :--- | :--- | :--- |
| `UAT-S2-01` | `US-01` | Akses dashboard & live stream `/video_feed` | `app.py` (`index()`, `video_feed()`) + `templates/index.html` | Terimplementasi di kode *(uji runtime kamera belum dijalankan ulang pada sesi audit)* |
| `UAT-S2-02` | `US-01` | Pengalihan kamera Laptop ↔ IP Webcam HP & fallback standby | `core/camera.py` (`switch_camera()`, `is_ip_reachable()`, `_generate_fallback_frame()`) | Terimplementasi di kode *(uji koneksi HP perlu dijalankan di jaringan lokal)* |
| `UAT-S2-03` | `US-02` | Penolakan objek non-sendok pada kelas `OK` & prioritas deteksi `NG` | `core/detector.py` (`_is_valid_spoon_geometry()`, `_compute_iou()`) | Terimplementasi di kode |
| `UAT-S2-04` | `US-03`, `US-04` | Pembaruan statistik, log 50 entri, & reset batch via modal | `core/detector.py` (`get_stats()`, `reset_stats()`) + `templates/index.html` (`confirmReset()`) | Terimplementasi di kode |

#### 4.2.5 Sprint Review

Umpan balik dari Manajer Proyek / Klien (Syam Sarosa) pada Sprint Review 2:
1. Kontrol manual kamera laptop vs IP Webcam dan indikator visual `OK`/`NG` sudah sesuai alur operator, namun perlu penyempurnaan ketahanan terhadap pantulan cahaya logam sendok stainless steel (`EN-03`).
2. Diperlukan fitur ekspor log riwayat inspeksi ke berkas **CSV** agar laporan cacat dapat disimpan per shift (`US-05` ditambahkan ke Sprint 3).

#### 4.2.6 Sprint Retrospective

* **Stop:** Menyimpan perubahan kode hanya di mesin lokal tanpa sinkronisasi Git berkala.
* **Start:** Melakukan inisialisasi Git dan alur Pull Request terstruktur untuk pengembangan fitur.
* **Continue:** Memisahkan modul kamera (`core/camera.py`), detektor (`core/detector.py`), dan UI (`templates/index.html`) agar mudah dirawat.

#### 4.2.7 Bukti Kolaborasi Kode

* Kartu Sprint 2 telah tercatat granular pada GitHub Issues & Project Board `#6`: `#3` (`[PBL-S2-01]`), `#17` (`[PBL-S2-02]`), `#4` (`[PBL-S2-03]`), `#5` (`[PBL-S2-04]`), `#18` (`[PBL-S2-05]`), dan `#6` (`[PBL-S2-06]`), seluruhnya berstatus `CLOSED` / `Done` (total `24` SP).
* Belum ada commit/PR kode terpisah pada repositori GitHub `HanTechs/Automation-Defect-Detection-on-Spoons` untuk Sprint 2 (remote masih berisi 1 commit awal `0771b5a`).

---

### 4.3 Sprint 3: Penguatan Kualitas, Ekspor Log CSV, & Kesiapan Deployment (`EN-03`, `US-05`, `EN-04`)

**Sprint Goal:** Meningkatkan ketahanan deteksi pada kondisi pantulan cahaya stainless steel, menyediakan fitur ekspor log CSV, mengaudit kesesuaian laporan/board, dan menyiapkan rilis lokal `v3.0`.

#### 4.3.1 Sprint Planning

**Tabel 4.7 Sprint Backlog Sprint 3**

| ID | User Story / Enabler | PIC | SP | Status Akhir |
| :--- | :--- | :--- | :---: | :---: |
| `EN-03` | Optimasi Anti-Glare Stainless (CLAHE LAB), toggle mode AI/Stainless di UI, serta deteksi frame hijau/kosong. | Muhammad Farhan | 5 | Done |
| `US-05` | Ekspor riwayat log inspeksi ke format CSV (`/api/export_csv` & tombol di dashboard). | Muhammad Farhan | 5 | Done |
| `EN-04` | Pengujian performa akhir, sinkronisasi GitHub Board `#6`, & penyusunan laporan revisi `v3.0`. | Muhammad Farhan & M. Khairil Candra | 3 | In Progress |

#### 4.3.2 Pelaksanaan dan Pemantauan

**Tabel 4.8 Hambatan & Temuan Audit Selama Sprint 3**

| Tanggal / Tahap | Hambatan / Temuan Audit | Penyelesaian / Tindak Lanjut | Status |
| :--- | :--- | :--- | :---: |
| Tahap Penguatan | Pantulan cahaya pada permukaan sendok stainless steel mengganggu kontras tepi objek. | Menambahkan `preprocess_stainless_steel()` menggunakan CLAHE pada kanal L (`clipLimit=1.3`) yang dapat dinyalakan/matikan dari UI (`/api/set_detector_config`). | Selesai |
| Audit Codebase (`templates/index.html`) | Baris 693–699 pada `templates/index.html` masih menampilkan angka FPS simulasi JS (`24.5 ± 0.4`) alih-alih nilai `data.fps` yang dikirim `/api/stats`. | Dicatat sebagai temuan perbaikan minor pada rilis `v3.0` agar `#live-fps-val` membaca `data.fps` langsung dari backend. | Terbuka (Temuan Audit) |
| Audit Git & Board `#6` | Workspace lokal belum memiliki `.git`; sebelumnya `README.md` belum tersedia dan Board `#6` kosong (`0` item). | `README.md` telah dibuat, `docs/LAPORAN_PBL_REVISI.md` selesai disusun, dan Board `#6` telah diisi `20` kartu granular (`#1`–`#20`). Sisa pekerjaan di `#9`: inisialisasi `.git` & push GitHub. | Dalam Proses (`#9`) |

#### 4.3.3 Increment yang Dihasilkan

* **Anti-Glare Stainless Mode (`core/detector.py`):** Metode `preprocess_stainless_steel()` dan endpoint `POST /api/set_detector_config` untuk mengubah `conf_thresh`, `two_stage`, dan `stainless_mode` secara dinamis tanpa restart server.
* **Ekspor Riwayat CSV (`app.py` & `core/detector.py`):** Endpoint `GET /api/export_csv` menghasilkan file `log_inspeksi_sendok_YYYYMMDD_HHMMSS.csv`.

```python
# Cuplikan CLAHE Anti-Glare & Ekspor CSV (core/detector.py, baris 135-146 & 400-416)
def preprocess_stainless_steel(self, frame):
    if frame is None or not self.stainless_mode:
        return frame
    try:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
    except Exception:
        return frame

def export_csv_string(self):
    with self.lock:
        history_data = list(self.stats["history"])
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["No", "Waktu (Timestamp)", "Status (OK/NG)", "Confidence Score"])
    for item in history_data:
        writer.writerow([item.get("id", ""), item.get("timestamp", ""),
                         item.get("status", ""), item.get("confidence", "")])
    return output.getvalue()
```

#### 4.3.4 Pengujian Penerimaan (Sprint 3)

**Tabel 4.9 Verifikasi Fitur Sprint 3**

| ID Uji | Story | Skenario | Kondisi Aktual | Status |
| :--- | :--- | :--- | :--- | :---: |
| `UAT-S3-01` | `EN-03` | Aktivasi/nonaktifasi toggle `Smart Hybrid AI` & `Stainless: ON` | Endpoint `/api/set_detector_config` dan handler JS (`toggleTwoStage()`, `toggleStainlessMode()`) terpasang lengkap. | Lulus Verifikasi Kode *(butuh uji live kamera)* |
| `UAT-S3-02` | `US-05` | Pengunduhan file CSV melalui tombol `Ekspor CSV` | Tautan `/api/export_csv` menghasilkan header `Content-Disposition: attachment` berformat CSV 4 kolom. | Lulus Verifikasi Kode *(butuh uji klik browser)* |
| `UAT-S3-03` | `EN-04` | Benchmark FPS/latensi aktual & uji sampel lapangan di luar dataset | Belum dijalankan pada sesi audit (lingkungan `.venv` tidak berisi `ultralytics` yang lengkap dan `tools/pengujian` belum ada). | Menunggu Eksekusi Lokal |

#### 4.3.5 Sprint Review

Fitur ekspor CSV (`/api/export_csv`) dan toggle anti-glare stainless steel (`CLAHE LAB`) melengkapi kebutuhan operasional dasar; tim perlu menuntaskan perbaikan minor `#live-fps-val` di UI, push kode ke GitHub, serta pengujian benchmark lapangan terukur.

#### 4.3.6 Sprint Retrospective

* **Stop:** Menunda sinkronisasi commit kode dan papan kerja hingga akhir proyek.
* **Start:** Menjalankan checklist DoD secara ketat (termasuk verifikasi `data.fps` di UI dan dataset uji terpisah `Dataset/test/`).
* **Continue:** Menjaga konsistensi dokumentasi (`LAPORAN_PBL_REVISI.md`, `README.md`, dan GitHub Board `#6`) dengan kode aktual.

#### 4.3.7 Bukti Kolaborasi Kode

* Kartu Sprint 3 telah tercatat granular pada GitHub Issues & Project Board `#6`: `#7` (`[PBL-S3-01]` — `Done`), `#19` (`[PBL-S3-02]` — `Done`), `#8` (`[PBL-S3-03]` — `Done`), `#20` (`[PBL-S3-04]` — `Done`), dan `#9` (`[PBL-S3-05]` — `In Progress`) (total `13` SP).
* Sinkronisasi push kode lokal ke repositori `HanTechs/Automation-Defect-Detection-on-Spoons` menunggu konfirmasi pengguna sebelum eksekusi `git push`.

---

## BAB V — RILIS AKHIR DAN EVALUASI

### 5.1 Produk Rilis Akhir

* **Cara Pemasangan:** Aplikasi dijalankan secara *on-device* (lokal) sebagai web server **Flask** pada `http://localhost:5000` (`python app.py`, `threaded=True`, tanpa autentikasi operator sesuai konsep *kiosk mode*).
* **Versi & Spesifikasi Model Rilis (`v3.0`):**
  * **Model Stage 1 (COCO Gatekeeper):** `models/yolo26n.pt` — ukuran `5.570.671` byte (`5,31 MB`). *(Catatan: terdapat pula `yolo26n.pt` di root berukuran `5.544.453` byte dengan hash berbeda).*
  * **Model Stage 2 (Biner `OK`/`NG`):** `models/best.pt` — ukuran `5.456.581` byte (`5,20 MB`), hasil pelatihan `train.py` (73 epoch CPU, best epoch `48` dengan `mAP@0.5 = 99,5%`, `Precision = 97,82%`, `Recall = 100%`, `mAP@0.5:0.95 = 91,06%`).
  * **Waktu Inferensi & FPS Aktual:** Pada `core/detector.py`, smoothing EMA diinisialisasi pada `latency_ms = 40.0` ms dan `fps = 24.0`. Nilai FPS & latensi nyata saat inferensi *live* pada perangkat target belum diukur menggunakan skrip benchmark terpisah pada sesi audit ini.
  * **Hasil Uji Lapangan di Luar Dataset:** Belum tersedia catatan terverifikasi atau folder `Dataset/test/` di workspace saat ini.

**Tabel 5.1 Status Akhir Product Backlog**

| ID | User Story / Enabler (Ringkas) | Status | Catatan |
| :--- | :--- | :---: | :--- |
| `EN-01` | Kurasi *custom dataset* sendok biner (`NG`/`OK`) & arsitektur sistem | Selesai | `131` citra (`125` train, `6` valid) di `Dataset/` |
| `EN-02` | Pelatihan model YOLO26 & evaluasi bobot `models/best.pt` | Selesai | `mAP@0.5 = 99,5%` pada `Dataset/valid/` (`results.csv`) |
| `US-01` | Live stream MJPEG & switcher kamera manual (Laptop / IP Webcam) | Selesai | Terimplementasi di `app.py`, `core/camera.py`, `templates/index.html` |
| `US-02` | Deteksi & klasifikasi biner `OK`/`NG` (*Smart Hybrid Two-Stage*) | Selesai | Filter COCO cutlery + geometri + threshold adaptif `NG`/`OK` |
| `US-03` | Statistik batch (`Total`, `OK`, `NG`) & log riwayat *real-time* | Selesai | Maksimal 50 entri di memori, polling setiap 1 detik |
| `US-04` | Reset Counter batch dengan modal konfirmasi | Selesai | Endpoint `POST /api/reset` & modal `#resetModal` |
| `EN-03` | Optimasi stainless anti-glare (CLAHE) & keandalan stream kamera | Selesai | `preprocess_stainless_steel()` & socket pre-check |
| `US-05` | Ekspor riwayat log inspeksi ke berkas CSV | Selesai | Endpoint `GET /api/export_csv` |
| `EN-04` | Uji lapangan/benchmark akhir, sinkronisasi Git/Board `#6`, & laporan final | Dalam Proses | Laporan revisi, `README.md`, & kartu Board `#6` (`#20` Done) selesai; `#9` (fix FPS UI, benchmark live, & push GitHub) `In Progress` |

### 5.2 Rekapitulasi Pengujian dan Audit Definition of Done

**Tabel 5.2 Rekapitulasi Pengujian per Sprint**

| Sprint | Kasus Uji Terdefinisi | Lulus Verifikasi Kode | Belum Diuji Ulang Live / Gagal | Temuan / Bug Terbuka |
| :---: | :---: | :---: | :---: | :--- |
| **Sprint 1** | 2 (`EN-01`, `EN-02` + evaluasi `results.csv`) | 2 | 0 (uji dataset `test/` belum ada) | Dataset validasi sangat kecil (`6` gambar) |
| **Sprint 2** | 4 (`UAT-S2-01` s.d. `04`) | 4 (secara kode) | 4 menunggu eksekusi live server | Tidak ada crash kode terdeteksi secara statis |
| **Sprint 3** | 3 (`UAT-S3-01` s.d. `03`) | 2 (secara kode) | 1 (`UAT-S3-03` benchmark live) | `#live-fps-val` di `templates/index.html` masih simulasi JS; belum memakai `data.fps` backend |

**Tabel 5.3 Audit Definition of Done (DoD) Rilis `v3.0`**

| Butir DoD | Terpenuhi? | Bukti & Catatan Audit |
| :--- | :---: | :--- |
| 1. Seluruh fitur & acceptance criteria terimplementasi pada kode | **Ya (Kode)** | `app.py`, `core/camera.py`, `core/detector.py`, `templates/index.html`, `train.py` |
| 2. Kode melalui Pull Request, review, dan merge ke branch utama | **Belum** | Workspace lokal belum punya `.git`; remote GitHub baru memiliki 1 commit awal (`0771b5a`) dan 0 PR |
| 3. Tidak ada bug prioritas tinggi yang terbuka | **Sebagian** | Tidak ada blocker logika server, namun bug minor simulasi `#live-fps-val` di UI perlu dihubungkan ke `data.fps` |
| 4. Eksperimen tercatat (dataset, hyperparameter, metrik, bobot model) | **Ya** | `Dataset/data.yaml`, `Dataset/README.roboflow.txt`, `args.yaml`, `results.csv`, `models/best.pt` |
| 5. Skrip pelatihan & aplikasi dapat dijalankan ulang dari repositori | **Sebagian** | `train.py` & `app.py` tersedia lengkap, namun `.venv` lokal perlu perbaikan/instalasi ulang paket (`ultralytics`, `flask`) dan kode belum di-push ke GitHub |
| 6. Metrik model memenuhi target `mAP@0.5 >= 80%` pada data uji terpisah | **Sebagian** | `mAP@0.5 = 99,5%` tercapai pada `Dataset/valid/` (`6` citra), namun `Dataset/test/` terpisah belum tersedia |
| 7. Dokumentasi (`LAPORAN_PBL_REVISI.md` / `README.md`) mutakhir | **Ya** | `docs/LAPORAN_PBL_REVISI.md` dan `README.md` lokal telah disinkronkan dengan kode aktual dan Board `#6` |

### 5.3 Evaluasi Proses dan Refleksi Individu

**Tabel 5.4 Velocity Tim per Sprint**

| Sprint | Story Point Direncanakan | Story Point Selesai | Catatan |
| :---: | :---: | :---: | :--- |
| **Sprint 1** | 16 (`EN-01`: 8, `EN-02`: 8) | 16 | Dataset Roboflow v2 & model `best.pt` selesai |
| **Sprint 2** | 24 (`US-01`: 8, `US-02`: 8, `US-03`: 5, `US-04`: 3) | 24 | Backend Flask, Two-Stage pipeline, kamera, & dashboard selesai |
| **Sprint 3** | 13 (`EN-03`: 5, `US-05`: 5, `EN-04`: 3) | 12 *(1 dalam proses)* | `#7`, `#19`, `#8`, `#20` selesai (`12` SP); `#9` `[PBL-S3-05]` (`1` SP) menunggu fix FPS UI, uji live, & push GitHub |
| **Total** | **53 SP** | **52 SP (98,1%)** | **1 SP (`#9` / `EN-04`) berstatus `In Progress`** |

**Tabel 5.5 Kontribusi dan Refleksi Individu**

| Nama (NIM) | Peran Lintas Sprint | Modul Utama | Kesenjangan Kompetensi | Cara Belajar Mandiri |
| :--- | :--- | :--- | :--- | :--- |
| **Muhammad Farhan** (`3312511005`) | PO (S1), Dev (S2), SM (S3) | `train.py`, `core/detector.py`, `core/camera.py`, `app.py` | Penanganan *false positive* objek non-sendok, silau logam stainless steel, serta konsistensi riwayat Git/PR sejak awal | Eksperimen arsitektur Two-Stage COCO + custom YOLO26, dokumentasi Ultralytics & OpenCV CLAHE |
| **M. Khairil Candra** (`3312511014`) | SM (S1), PO (S2), Dev (S3) | `templates/index.html`, pengujian antarmuka | Sinkronisasi metrik *real-time* frontend dengan API backend dan manajemen pengujian terstruktur | Dokumentasi Tailwind CSS, Fetch API polling, dan skenario uji UAT berbasis acceptance criteria |

### 5.4 Kesimpulan

**Tabel 5.6 Ketercapaian Tujuan (Menjawab Subbab 1.3)**

| Tujuan (Subbab 1.3) | Tercapai? | Bukti Faktual |
| :--- | :---: | :--- |
| 1. Sistem deteksi cacat sendok otomatis berbasis YOLO dengan akurasi `mAP@0.5 >= 80%`. | **Ya (Validasi Pelatihan)** | Model `models/best.pt` (`YOLO26n`) mencapai `mAP@0.5 = 0.995` (`99,5%`) dan `mAP@0.5:0.95 = 0.9106` pada epoch 48 di `results.csv`, terintegrasi dengan pipeline *Smart Hybrid Two-Stage* di `core/detector.py`. *(Perlu validasi lanjutan pada dataset uji lapangan terpisah).* |
| 2. Web dashboard Flask + Tailwind CSS dengan *live stream*, statistik real-time, & target `15–30 FPS`. | **Sebagian Besar** | Dashboard `templates/index.html`, stream MJPEG `/video_feed`, switcher kamera, reset batch, dan ekspor CSV (`/api/export_csv`) telah terimplementasi di `app.py`; pengukuran FPS live aktual masih perlu dijalankan setelah menghubungkan UI `#live-fps-val` ke `data.fps` backend. |

### 5.5 Saran dan Backlog Lanjutan

1. **Perluasan Dataset & Uji Independen:** Menambah foto sendok di kondisi pencahayaan pabrik nyata dan memisahkan folder `Dataset/test/` minimal 15–20% dari total data untuk evaluasi generalisasi yang objektif.
2. **Perbaikan Minor UI FPS (`templates/index.html`):** Mengganti kalkulasi FPS simulasi (`baseFps + jitter`) pada baris 693–699 dengan pembacaan langsung `data.fps` dari respons `/api/stats`.
3. **Pengujian Benchmark Terautomasi:** Membuat skrip pengujian di `tools/` untuk mencatat nilai rata-rata latency (ms), FPS, serta konsumsi CPU/RAM pada sampel video/foto lapangan.
4. **Disiplin Git & Board Sejak Awal:** Melakukan `git init`, push kode ke `HanTechs/Automation-Defect-Detection-on-Spoons`, mengaktifkan branch protection, serta memperbarui status kartu di GitHub Project `#6`.
5. **Pengembangan Multi-Kelas & Integrasi Lanjut:** Memisahkan kembali kelas cacat spesifik (`Bent`, `Scratch`, `Stain`) apabila dataset per jenis cacat sudah mencukupi.

---

## DAFTAR PUSTAKA

* Cohn, M. (2004). *User stories applied: For agile software development*. Addison-Wesley Professional.
* Jocher, G., Chaurasia, A., & Qiu, J. (2023–2026). *Ultralytics YOLO Documentation*. https://docs.ultralytics.com/
* Martin, R. C. (2008). *Clean code: A handbook of agile software craftsmanship*. Prentice Hall.
* OpenCV Team. (2024). *OpenCV 4.10 Documentation — CLAHE & VideoCapture*. https://docs.opencv.org/
* Pallets Projects. (2024). *Flask Web Development Documentation (v3.0.3)*. https://flask.palletsprojects.com/
* Schwaber, K., & Sutherland, J. (2020). *The Scrum guide: The definitive guide to Scrum*. Scrum.org.
* Roboflow Dataset. (2026). *Autmation Defect Detection Spoon (v2)* [CC BY 4.0]. https://universe.roboflow.com/muhammad-farhan-s-workspace/autmation-defect-detection-spoon/dataset/2
* Repositori Proyek PBLIF3-MD02. (2026). *Automation-Defect-Detection-on-Spoons*. https://github.com/HanTechs/Automation-Defect-Detection-on-Spoons.git

---

## LAMPIRAN

### Lampiran A. Ringkasan Penggalian Kebutuhan
Penggalian kebutuhan dilakukan melalui wawancara dan observasi alur QC manual bersama Manajer Proyek / Klien (Syam Sarosa), menghasilkan kebutuhan utama: klasifikasi biner cepat (`OK`/`NG`), toleransi pantulan cahaya pada sendok logam, fleksibilitas kamera (Laptop & HP IP Webcam), pencatatan statistik batch, serta ekspor CSV.

### Lampiran B. Product Backlog Lengkap
Rekapitulasi 20 kartu kerja granular hasil pemecahan 9 item backlog utama (`EN-01`–`EN-04`, `US-01`–`US-05`) dan fase perencanaan Sprint 0 pada GitHub Project Board `#6`:

| Issue | Sprint | Story / Kode | Priority | Size | Estimate (SP) | Status |
| :---: | :---: | :--- | :---: | :---: | :-: | :---: |
| `#10`–`#14` | Sprint 0 | `S0-01` s.d. `S0-05` (Tim Scrum, Scope/As-Is-To-Be, Backlog, Arsitektur, UI/Git) | `P0`/`P1` | `S`/`M` | `10` | `Done` |
| `#1`, `#15` | Sprint 1 | `EN-01` (`[PBL-S1-01]`, `[PBL-S1-02]` — Kurasi & Pelabelan Dataset Roboflow v2) | `P0` | `M`, `S` | `8` (`5+3`) | `Done` |
| `#2`, `#16` | Sprint 1 | `EN-02` (`[PBL-S1-03]`, `[PBL-S1-04]` — Training YOLO26 & Evaluasi `best.pt`) | `P0` | `L`, `S` | `8` (`5+3`) | `Done` |
| `#3`, `#17` | Sprint 2 | `US-01` (`[PBL-S2-01]`, `[PBL-S2-02]` — `CameraManager` & Server Flask MJPEG) | `P0` | `M`, `M` | `8` (`5+3`) | `Done` |
| `#4` | Sprint 2 | `US-02` (`[PBL-S2-03]` — *Smart Hybrid Two-Stage YOLO26* & Filter Geometri) | `P0` | `L` | `8` | `Done` |
| `#5`, `#18` | Sprint 2 | `US-03` (`[PBL-S2-04]`, `[PBL-S2-05]` — Dashboard Tailwind & Stabilisasi Counter) | `P0` | `M`, `S` | `5` (`3+2`) | `Done` |
| `#6` | Sprint 2 | `US-04` (`[PBL-S2-06]` — Reset Counter Batch & Modal Konfirmasi) | `P1` | `S` | `3` | `Done` |
| `#7`, `#19` | Sprint 3 | `EN-03` (`[PBL-S3-01]`, `[PBL-S3-02]` — CLAHE Stainless & Keandalan Kamera) | `P0` | `M`, `S` | `5` (`3+2`) | `Done` |
| `#8` | Sprint 3 | `US-05` (`[PBL-S3-03]` — Ekspor Riwayat Log Inspeksi ke CSV) | `P1` | `M` | `5` | `Done` |
| `#20`, `#9` | Sprint 3 | `EN-04` (`[PBL-S3-04]` Audit & Laporan `Done`; `[PBL-S3-05]` Fix FPS/Benchmark/Push) | `P0` | `S`, `S` | `3` (`2+1`) | `Done` / `In Progress` |

### Lampiran C. Matriks Pengujian & Temuan Audit
Merangkum verifikasi statis modul `app.py`, `core/camera.py`, `core/detector.py`, `templates/index.html`, dan `train.py` (Tabel 4.6 & Tabel 4.9) serta temuan audit:
1. Tidak adanya direktori `.git` lokal pada workspace saat audit (`README.md` lokal telah disusun dan disinkronkan setelah audit).
2. Tidak adanya `Dataset/test/` di direktori lokal meskipun tertera di `Dataset/data.yaml`.
3. Perbedaan `yolo26n.pt` di root (`5.544.453` B) dan `models/yolo26n.pt` (`5.570.671` B).
4. Nilai FPS di header `templates/index.html` masih memakai simulasi JS (`24.5 ± 0.4`), belum terhubung ke `data.fps` dari `/api/stats`.

### Lampiran D. Notulen Sprint Review dan Retrospective
* **Sprint 1 (Peserta: Muhammad Farhan, M. Khairil Candra):** Review model `best.pt` (`mAP@0.5 = 99,5%` pada validasi) mengidentifikasi perlunya penyaringan objek non-sendok. Retrospektif: *Stop* single-stage tanpa filter konteks; *Start* pipeline Two-Stage COCO Gatekeeper; *Continue* pencatatan hyperparameter `args.yaml`.
* **Sprint 2 (Peserta: Syam Sarosa, Muhammad Farhan, M. Khairil Candra):** Umpan balik klien menyetujui switcher kamera manual dan dashboard biner `OK`/`NG`, serta menambahkan kebutuhan ekspor CSV (`US-05`) dan ketahanan pantulan logam (`EN-03`). Retrospektif: *Stop* menyimpan perubahan tanpa Git; *Start* alur PR terstruktur; *Continue* modularisasi `core/`.
* **Sprint 3 (Peserta: Muhammad Farhan, M. Khairil Candra):** Peninjauan fitur CLAHE, socket pre-check kamera, ekspor CSV, serta audit sinkronisasi Board `#6` (20 kartu granular). Retrospektif: *Stop* menunda sinkronisasi repositori; *Start* eksekusi uji lapangan & perbaikan `#live-fps-val`; *Continue* pemutakhiran dokumentasi berbasis bukti kode.

### Lampiran E. Dokumentasi Data dan Eksperimen Model
* **Dataset:** `Dataset/data.yaml` (`nc: 2`, `names: ['NG', 'OK']`, Roboflow v2, `125` train / `6` valid).
* **Skrip Pelatihan:** `train.py` (`YOLO("yolo26n.pt")`, `imgsz=640`, `batch=8`, `epochs=150`, `patience=25`, `device=cpu`, `workers=0`).
* **Artefak Hasil:** `runs/detect/runs/detect/spoon_qc_local/args.yaml`, `results.csv` (73 epoch, best epoch 48: `mAP@0.5=0.995`, `mAP@0.5:0.95=0.91063`, `P=0.97818`, `R=1.0`), `confusion_matrix.png`, `BoxF1_curve.png`, `BoxPR_curve.png`, dan `models/best.pt` (`5,20 MB`).

### Lampiran F. Tautan Luaran Proyek

| Luaran | Tautan |
| :--- | :--- |
| **Repositori GitHub** | https://github.com/HanTechs/Automation-Defect-Detection-on-Spoons.git |
| **GitHub Project Board `#6`** | https://github.com/users/HanTechs/projects/6 |
| **Dataset Roboflow (CC BY 4.0)** | https://universe.roboflow.com/muhammad-farhan-s-workspace/autmation-defect-detection-spoon/dataset/2 |
| **Aplikasi Lokal** | `http://localhost:5000` (dijalankan melalui `app.py`) |
| **Video Demo & Presentasi** | `[Belum ditautkan]` |
| **Manual Book & Poster** | `[Belum ditautkan]` |

### Lampiran G. Pernyataan Orisinalitas dan Penggunaan Alat Bantu AI
Kami menyatakan bahwa laporan dan produk proyek `PBLIF3-MD02` adalah hasil kerja tim kami. Penggunaan pustaka pihak ketiga (`Ultralytics`, `Flask`, `OpenCV`, `Tailwind CSS`) dan dataset Roboflow (`CC BY 4.0`) telah dicantumkan sumbernya. Alat bantu AI digunakan sebagai asisten debugging, audit kode, dan penyusunan/sinkronisasi dokumentasi laporan yang seluruh keluarannya telah diperiksa terhadap kode dan log pelatihan aktual.

| Nama (NIM) | Peran | Tanda Tangan |
| :--- | :--- | :--- |
| Muhammad Farhan (`3312511005`) | Ketua / Backend & AI | |
| M. Khairil Candra (`3312511014`) | Anggota / Frontend & Pengujian | |
