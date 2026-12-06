# Antigravity AI Agent Rules: Audit, Revisi & Sinkronisasi Laporan PBL (PBLIF3-MD02)

## 1. Konteks Proyek & Identitas Baku

- **Kode & Judul**: `PBLIF3-MD02` — _Sistem Inspeksi Quality Control Otomatis Berbasis Computer Vision Menggunakan YOLO untuk Deteksi Cacat Produk Sendok_
- **Mata Kuliah**: IF314 Proyek Inovasi Agile — Politeknik Negeri Batam (2026)
- **Tim Pengembang**:
  - Ketua: `3312511005` — Muhammad Farhan (`@HanTechs` — Backend, AI Model YOLO, Integrasi & GitHub Repo)
  - Anggota: `3312511014` — M. Khairil Candra (Frontend UI/UX, Dashboard & Pengujian)
- **Manajer Proyek / Klien**: Syam Sarosa
- **Repositori GitHub Resmi**: `https://github.com/HanTechs/Automation-Defect-Detection-on-Spoons.git`
- **GitHub Owner & Repo**: `HanTechs/Automation-Defect-Detection-on-Spoons`
- **GitHub Project Board**: `https://github.com/users/HanTechs/projects/6` (Project Number: `6`)

---

## 2. Strict Rules (Aturan Wajib & Anti-Halusinasi)

- **Rule 1 — Verifikasi 100% dari Codebase & Git**: Dilarang mengarang metrik akurasi (`mAP@0.5`, `Precision`, `Recall`, `F1-score`, `FPS`), nama file, struktur folder, atau riwayat commit. Semua angka dan klaim teknis wajib diambil langsung dari file kode (`app.py`, `core/*.py`, `train.py`), hasil training (`runs/`), `requirements.txt`, dan `git log`.
- **Rule 2 — Perlindungan Kode & Rahasia**: Dilarang mengubah logika kode aplikasi saat menjalankan tugas revisi laporan, dan dilarang melakukan `git add` pada file `.env`, dataset mentah, atau file model berat (`*.pt`) jika belum masuk `.gitignore`. Output revisi laporan disimpan dalam format Markdown terstruktur di `docs/LAPORAN_PBL_REVISI.md`.
- **Rule 3 — Konsistensi Struktur 3 Sprint**: Seluruh tabel pada Bab II (Tabel 2.1, 2.2, 2.4), Bab III (Tabel 3.2), Bab IV (4.1, 4.2, 4.3), dan Bab V (Tabel 5.2, 5.4) WAJIB menggunakan skema **3 Sprint Utama** agar tidak terjadi konflik penomoran sprint.
- **Rule 4 — Keselarasan Arsitektur Teknis & Tautan**: Pastikan seluruh tautan repositori pada Identitas Proyek, Daftar Pustaka, dan Lampiran F diperbarui ke `https://github.com/HanTechs/Automation-Defect-Detection-on-Spoons.git`, tautan Board proyek diperbarui ke `https://github.com/users/HanTechs/projects/6`, serta gunakan terminologi arsitektur model yang seragam sesuai kode aktual.
- **Rule 5 — Konfirmasi Push & Perubahan Eksternal**: Dilarang menjalankan `git push` atau mengeksekusi pembuatan/perubahan kartu di GitHub Board `#6` tanpa menampilkan ringkasan rencana dan meminta konfirmasi pengguna terlebih dahulu.

---

## 3. SOP Revisi & Penyelesaian Laporan (Eksekusi Berurutan)

Setiap kali diminta merevisi atau menyinkronkan laporan PBL, jalankan langkah berikut secara berurutan:

### Langkah 1: Audit Codebase, Git & GitHub Board #6

1. Pindai struktur direktori aktual (`core/`, `models/`, `Dataset/`, `templates/`, `runs/`, `app.py`, `train.py`, `yolo26n.pt`, `camera_config.json`, `requirements.txt`, `README.md`).
2. Baca file deteksi utama (`core/detector.py`, `core/camera.py`, `app.py`, `train.py`) untuk mencatat versi model aktual (`yolo26n.pt` / `best.pt`), class label (`OK`, `NG`, `Bent`, `Scratch`), fitur tambahan (seperti CLAHE, EthicsGuard, CSV Export, Camera Switcher), serta endpoint API.
3. Jalankan perintah Git & GitHub CLI berikut untuk mendata riwayat proyek secara faktual:
   - `git log --oneline -n 30`
   - `git shortlog -sn`
   - `gh issue list --repo HanTechs/Automation-Defect-Detection-on-Spoons --state all --limit 100`
   - `gh pr list --repo HanTechs/Automation-Defect-Detection-on-Spoons --state all --limit 100`
   - `gh project item-list 6 --owner HanTechs --format json`

### Langkah 2: Perbaikan Inkonsistensi Bab I – Bab III

1. **Identitas Proyek**: Ubah URL Repositori GitHub menjadi `https://github.com/HanTechs/Automation-Defect-Detection-on-Spoons.git` dan Board proyek menjadi `https://github.com/users/HanTechs/projects/6`.
2. **Bab I (Tabel 1.2, 1.3, 1.4)**: Perbarui ruang lingkup dan teknologi agar mencerminkan kemampuan kode aktual (termasuk deteksi jenis cacat `Bent`/`Scratch` yang dipetakan ke status universal `OK`/`NG`, serta modul tambahan yang ada di codebase).
3. **Bab II (Tabel 2.1, 2.2, 2.4)**: Konsolidasikan jadwal menjadi **3 Sprint Utama**:
   - **Sprint 1**: Perancangan Sistem, Kurasi Custom Dataset Sendok (`OK`/`NG`), & Pelatihan Model Baseline (`EN-01`, `EN-02`).
   - **Sprint 2**: Pengembangan Backend Flask, Two-Stage YOLO Pipeline, Web Dashboard Real-Time, & Integrasi Kamera (`US-01`, `US-02`, `US-03`, `US-04`).
   - **Sprint 3**: Penguatan Kualitas (Mitigasi Glare/False Positive, Privacy/EthicsGuard), Ekspor Log CSV (`US-05`), Pengujian UAT/Performa Akhir, & Deployment (`v3.0`).
4. **Bab III (Tabel 3.2 & 3.4)**: Sesuaikan rencana eksperimen per sprint menjadi 3 Sprint dan tambahkan catatan perubahan desain dari _Single-Stage_ ke _Two-Stage YOLO Pipeline_ serta penambahan fitur hasil review klien.

### Langkah 3: Melengkapi Bab IV (Sprint 1, Sprint 2, Sprint 3)

1. Ganti placeholder `[Sprint Goal]` pada 4.1, 4.2, dan 4.3 dengan tujuan sprint yang spesifik.
2. Lengkapi seluruh subbab **4.2 (Sprint 2)** dan **4.3 (Sprint 3)** (Sprint Planning, Pelaksanaan, Increment + potongan kode relevan, Pengujian Penerimaan UAT, Sprint Review, Sprint Retrospective, dan Bukti Kolaborasi Kode dari `git log` & `gh pr list`).

### Langkah 4: Melengkapi Bab V & Lampiran (A – G)

1. Isi **5.1 Produk Rilis Akhir** berdasarkan spesifikasi model aktual (`best.pt`, ukuran file MB, rata-rata waktu inferensi ms, dan FPS aktual dari hasil benchmark).
2. Isi **5.2 Rekapitulasi Pengujian & Audit DoD** serta **5.3 Evaluasi Proses & Velocity** (menghitung total Story Point terencana vs selesai per sprint dari data GitHub Issues/Board `#6`).
3. Isi **5.4 Kesimpulan** (menjawab langsung 2 tujuan di Subbab 1.3 dengan angka metrik aktual) dan **5.5 Saran & Backlog Lanjutan**.
4. Lengkapi draf **Lampiran B, C, D, E, F, dan G** sesuai data repositori dan riwayat sprint.

### Langkah 5: Output & Sinkronisasi Git

1. Simpan hasil lengkap ke `docs/LAPORAN_PBL_REVISI.md` dan sinkronkan ringkasannya ke `README.md`.
2. Tampilkan daftar perubahan yang telah direvisi kepada pengguna, lalu lakukan `git add docs/LAPORAN_PBL_REVISI.md README.md` & `git commit -m "docs(report): revisi dan sinkronisasi laporan PBL Sprint 1-3"`.

---

## 4. GitHub Projects Board (#6) & Issue Sync Rules

### Format Standar Issue & Kartu Board

Setiap kali membuat, memeriksa, atau menyinkronkan tugas dengan GitHub Issue & Project Board `#6`, wajib mengikuti format standar berikut:

- **Judul Kartu**: `[PBL-S<SPRINT>-<NO>] <Judul Tugas>` atau `<ID_STORY> — <Judul Tugas>` (contoh: `[PBL-S1-01] EN-01 — Kurasi Custom Dataset Sendok OK dan NG`)
- **Struktur Body Issue**:

  ```markdown
  ## User Story

  Sebagai <peran>,
  saya ingin <tujuan/fitur>,
  sehingga <manfaat bagi sistem/tim>.

  ## Pekerjaan yang dilakukan

  - [ ] <Daftar pekerjaan rincian teknis>

  ## Definition of Done (DoD)

  - [ ] <Kriteria bukti dan penyelesaian verifikasi>
  ```
