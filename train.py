import os
import shutil
import torch
from ultralytics import YOLO

def main():
    # Cek otomatis apakah laptop memiliki GPU NVIDIA (CUDA) atau memakai CPU
    device_target = 0 if torch.cuda.is_available() else "cpu"
    print(f"[Training] Menggunakan perangkat: {device_target}")

    # Load model dasar YOLO26 nano yang sudah ada di folder proyek
    model = YOLO("yolo26n.pt")

    # Jalankan proses training
    results = model.train(
        data=os.path.abspath("Dataset/data.yaml"),
        epochs=150,
        patience=25,
        imgsz=640,
        batch=8,
        device=device_target,
        workers=0,  # Wajib 0 di Windows agar tidak error multiprocessing
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        plots=True,
        save=True,
        project="runs/detect",
        name="spoon_qc_local",
        exist_ok=True,
        # --- Pengaturan Khusus Dataset Hasil Augmentasi Roboflow ---
        mosaic=0.0,
        mixup=0.0,
        hsv_h=0.0,
        hsv_s=0.1,
        hsv_v=0.15,
        degrees=0.0,
        scale=0.2,
        fliplr=0.0,
        flipud=0.0,
    )

    # Otomatis salin best.pt hasil training terbaru ke folder models/best.pt
    best_weight_src = os.path.join("runs", "detect", "spoon_qc_local", "weights", "best.pt")
    best_weight_dst = os.path.join("models", "best.pt")

    if os.path.exists(best_weight_src):
        shutil.copy2(best_weight_src, best_weight_dst)
        print(f"\n[Selesai] Model terbaru berhasil disalin ke: {best_weight_dst}")
    else:
        print("\n[Peringatan] File best.pt tidak ditemukan, cek folder runs/detect/spoon_qc_local.")

if __name__ == "__main__":
    main()