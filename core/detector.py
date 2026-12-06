"""
Modul Deteksi Cacat Sendok Biner (OK vs NG) Berbasis Smart Hybrid Two-Stage YOLO (core/detector.py)
Proyek: Sistem Inspeksi QC Sendok Otomatis (PBLIF3-MD02) - YOLO26
Pengembang: Muhammad Farhan (Backend & AI) & M. Khairil Candra (Frontend & Testing)
"""

import os
import cv2
import time
import io
import csv
import threading
from datetime import datetime
from ultralytics import YOLO


class SpoonDefectDetector:
    """
    Detektor kualitas produk sendok biner (OK vs NG) berbasis Smart Hybrid Two-Stage YOLO26.
    Dilengkapi threshold adaptif untuk kelas NG, validasi silang IoU COCO Gatekeeper,
    dan log diagnostik real-time.
    """

    def __init__(
        self,
        model_path="models/best.pt",
        coco_model_path="models/yolo26n.pt",
        conf_thresh=0.45,
        ng_conf_thresh=0.25,
        coco_conf=0.20,
        two_stage=True,
        stainless_mode=False
    ):
        self.lock = threading.Lock()
        self.conf_thresh = conf_thresh
        self.ng_conf_thresh = ng_conf_thresh
        self.coco_conf = coco_conf
        self.two_stage = two_stage
        self.stainless_mode = stainless_mode

        # ID kelas COCO untuk peralatan makan logam (42: fork, 43: knife, 44: spoon)
        self.COCO_CUTLERY_IDS = {42, 43, 44}
        self.min_spoon_area = 1500

        print(f"[Detector] [Stage 1] Memuat model COCO Gatekeeper: {coco_model_path}")
        if not os.path.exists(coco_model_path) and os.path.exists("yolo26n.pt"):
            coco_model_path = "yolo26n.pt"
        self.coco_model = YOLO(coco_model_path)

        print(f"[Detector] [Stage 2] Memuat model biner OK/NG: {model_path}")
        self.model = YOLO(model_path)
        self.class_names = self.model.names
        print(f"[Detector] Kelas model aktif: {self.class_names}")

        # Identifikasi ID kelas biner NG dan OK secara langsung
        self.ng_class_id = None
        self.ok_class_id = None
        for cid, cname in self.class_names.items():
            name_upper = str(cname).strip().upper()
            if name_upper == "NG":
                self.ng_class_id = cid
            elif name_upper == "OK":
                self.ok_class_id = cid

        # Fallback jika urutan kelas standar (0: NG, 1: OK)
        if self.ng_class_id is None and self.ok_class_id is None and len(self.class_names) >= 2:
            self.ng_class_id = 0
            self.ok_class_id = 1

        print(f"[Detector] Mapping Biner => NG_ID: {self.ng_class_id}, OK_ID: {self.ok_class_id}")

        self.stats = {
            "total_inspected": 0,
            "total_ok": 0,
            "total_ng": 0,
            "current_status": "STANDBY",
            "last_defect": "None",
            "history": []
        }

        self.standby_timeout = 1.0
        self.cooldown_period = 1.0
        self.last_seen_time = time.time()
        self.last_counted_time = 0
        self.is_current_counted = False
        self.last_recorded_status = None
        self.ok_streak = 0
        self.ng_streak = 0

        self.fps = 24.0
        self.latency_ms = 40.0
        self.alpha_smooth = 0.15

        self.COLOR_OK = (16, 185, 129)   # Emerald #10B981
        self.COLOR_NG = (68, 68, 239)    # Crimson #EF4444

    def set_two_stage(self, enabled: bool):
        with self.lock:
            self.two_stage = enabled

    def set_stainless_mode(self, enabled: bool):
        with self.lock:
            self.stainless_mode = enabled

    def set_confidence(self, conf: float):
        with self.lock:
            self.conf_thresh = max(0.1, min(0.99, conf))
            # Jaga sensitivitas NG tetap proporsional di bawah threshold OK
            self.ng_conf_thresh = max(0.15, min(self.conf_thresh, round(self.conf_thresh * 0.65, 2)))

    def _is_valid_spoon_geometry(self, xyxy) -> bool:
        """Memvalidasi luas area dan rasio bentuk memanjang sendok."""
        w = max(1, xyxy[2] - xyxy[0])
        h = max(1, xyxy[3] - xyxy[1])
        if (w * h) < self.min_spoon_area:
            return False
        aspect_ratio = max(w, h) / min(w, h)
        return 1.5 <= aspect_ratio <= 9.0

    def _compute_iou(self, boxA, boxB) -> float:
        """Menghitung irisan Intersection over Union (IoU) antara box best.pt dan COCO."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0

        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea)

    def preprocess_stainless_steel(self, frame):
        """CLAHE ringan opsional untuk mengurangi silau pantulan lampu."""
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

    def _draw_modern_bbox(self, frame, x1, y1, x2, y2, color, label, conf_str):
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, min(x1, w_frame - 1))
        y1 = max(0, min(y1, h_frame - 1))
        x2 = max(0, min(x2, w_frame - 1))
        y2 = max(0, min(y2, h_frame - 1))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        corner_len = min(22, max(8, int((x2 - x1) * 0.12)))
        t = 3
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, t)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, t)
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, t)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, t)
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, t)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, t)
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, t)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, t)

        badge_text = f"{label} | {conf_str}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thick = 1

        (text_w, text_h), _ = cv2.getTextSize(badge_text, font, font_scale, font_thick)
        badge_h = text_h + 10
        badge_w = text_w + 14

        badge_y1 = y1 - badge_h if (y1 - badge_h) > 5 else y1 + 5
        badge_y2 = badge_y1 + badge_h
        badge_x1 = x1
        badge_x2 = x1 + badge_w

        cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), color, -1)
        cv2.putText(frame, badge_text, (badge_x1 + 7, badge_y2 - 6),
                    font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

    def process_frame(self, frame):
        if frame is None:
            return frame

        t_start = time.perf_counter()
        annotated_frame = frame.copy()
        now = time.time()

        infer_frame = self.preprocess_stainless_steel(frame) if self.stainless_mode else frame

        # 1. Stage 1: COCO Gatekeeper (Validasi area objek alat makan)
        coco_boxes_list = []
        if self.two_stage:
            coco_results = self.coco_model(
                frame,
                classes=list(self.COCO_CUTLERY_IDS),
                conf=self.coco_conf,
                verbose=False
            )
            coco_boxes = coco_results[0].boxes if len(coco_results) > 0 else []
            for box in coco_boxes:
                xyxy = [int(v) for v in box.xyxy[0].tolist()]
                if self._is_valid_spoon_geometry(xyxy):
                    coco_boxes_list.append(xyxy)

        # 2. Stage 2: Inferensi Model Biner (OK vs NG)
        # Menggunakan conf rendah (0.20) pada inferensi awal agar prediksi NG lemah tetap tertangkap
        min_infer_conf = min(0.20, self.ng_conf_thresh, self.conf_thresh)
        defect_results = self.model(infer_frame, conf=min_infer_conf, verbose=False)
        defect_boxes = defect_results[0].boxes if len(defect_results) > 0 else []

        # Log diagnostik mentah setiap 1 detik di terminal untuk memantau skor NG vs OK
        if len(defect_boxes) > 0:
            if not hasattr(self, "_last_log") or (now - self._last_log >= 1.0):
                self._last_log = now
                raw_info = [
                    f"{self.class_names[int(b.cls[0])]}: {float(b.conf[0])*100:.1f}%"
                    for b in defect_boxes
                ]
                print(f"[RAW AI] Terdeteksi: {raw_info} | COCO Cutlery: {len(coco_boxes_list)}")

        valid_items = []
        for box in defect_boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = [int(v) for v in box.xyxy[0].tolist()]

            if not self._is_valid_spoon_geometry(xyxy):
                continue

            is_ng = (cls_id == self.ng_class_id)

            # Terapkan threshold berbeda: NG lebih sensitif (0.25), OK sesuai slider (0.45)
            required_conf = self.ng_conf_thresh if is_ng else self.conf_thresh
            if conf < required_conf:
                continue

            # Validasi COCO hanya memfilter kelas OK agar meja/tangan tidak dianggap OK;
            # kelas NG (sendok bengkok/cacat) lolos langsung tanpa diblokir COCO
            if self.two_stage and not is_ng:
                if len(coco_boxes_list) > 0:
                    max_iou = max(self._compute_iou(xyxy, cbox) for cbox in coco_boxes_list)
                    if max_iou < 0.20:
                        continue
                elif conf < 0.55:
                    continue

            valid_items.append({
                "box": xyxy,
                "is_ng": is_ng,
                "conf": conf
            })

        # 3. Keputusan Biner (OK atau NG)
        has_spoon = len(valid_items) > 0
        frame_status = "STANDBY"
        boxes_to_draw = []
        max_ng_conf = 0.0
        max_ok_conf = 0.0

        if has_spoon:
            ng_items = [it for it in valid_items if it["is_ng"]]
            ok_items = [it for it in valid_items if not it["is_ng"]]

            if ng_items:
                max_ng_conf = max(it["conf"] for it in ng_items)
            if ok_items:
                max_ok_conf = max(it["conf"] for it in ok_items)

            # Jika NG terdeteksi dengan skor layak (>= ng_conf_thresh), prioritaskan NG
            if ng_items and (max_ng_conf >= max_ok_conf or max_ng_conf >= 0.35):
                frame_status = "NG"
                for it in ng_items:
                    boxes_to_draw.append({
                        "box": it["box"],
                        "color": self.COLOR_NG,
                        "label": "NG",
                        "conf": it["conf"]
                    })
            else:
                frame_status = "OK"
                for it in ok_items:
                    boxes_to_draw.append({
                        "box": it["box"],
                        "color": self.COLOR_OK,
                        "label": "OK",
                        "conf": it["conf"]
                    })

        # 4. Visualisasi Bounding Box & Akumulasi Statistik
        if has_spoon:
            self.last_seen_time = now

            if self.is_current_counted and self.last_recorded_status is not None:
                frame_status = self.last_recorded_status
                locked_color = self.COLOR_OK if self.last_recorded_status == "OK" else self.COLOR_NG
                for item in boxes_to_draw:
                    item["color"] = locked_color
                    item["label"] = self.last_recorded_status

            for item in boxes_to_draw:
                b = item["box"]
                conf_str = f"{item['conf'] * 100:.1f}%"
                self._draw_modern_bbox(
                    annotated_frame,
                    b[0], b[1], b[2], b[3],
                    item["color"], item["label"], conf_str
                )

            frame_conf = max_ng_conf if frame_status == "NG" else max_ok_conf

            with self.lock:
                self.stats["current_status"] = frame_status
                self.stats["last_defect"] = "NG" if frame_status == "NG" else "None"

                if not self.is_current_counted:
                    if frame_status == "OK":
                        self.ok_streak += 1
                        self.ng_streak = 0
                    elif frame_status == "NG":
                        self.ng_streak += 1
                        self.ok_streak = 0

                    cooldown_ok = (now - self.last_counted_time) >= self.cooldown_period
                    status_confirmed = (self.ok_streak >= 3) or (self.ng_streak >= 3)

                    if cooldown_ok and status_confirmed:
                        self.stats["total_inspected"] += 1
                        if frame_status == "NG":
                            self.stats["total_ng"] += 1
                        else:
                            self.stats["total_ok"] += 1

                        self.is_current_counted = True
                        self.last_counted_time = now
                        self.last_recorded_status = frame_status
                        self.ok_streak = 0
                        self.ng_streak = 0

                        self.stats["history"].append({
                            "id": self.stats["total_inspected"],
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                            "status": frame_status,
                            "confidence": f"{frame_conf * 100:.1f}%"
                        })
                        if len(self.stats["history"]) > 50:
                            self.stats["history"].pop(0)
        else:
            if (now - self.last_seen_time) > self.standby_timeout:
                with self.lock:
                    self.stats["current_status"] = "STANDBY"
                    self.stats["last_defect"] = "None"
                    self.is_current_counted = False
                    self.last_recorded_status = None
                    self.ok_streak = 0
                    self.ng_streak = 0

        t_lat = (time.perf_counter() - t_start) * 1000.0
        self.latency_ms = (1.0 - self.alpha_smooth) * self.latency_ms + self.alpha_smooth * max(t_lat, 1.0)
        curr_fps = 1000.0 / max(self.latency_ms, 1.0)
        self.fps = (1.0 - self.alpha_smooth) * self.fps + self.alpha_smooth * curr_fps

        return annotated_frame

    def get_stats(self):
        with self.lock:
            return {
                "total_inspected": self.stats["total_inspected"],
                "total_ok": self.stats["total_ok"],
                "total_ng": self.stats["total_ng"],
                "current_status": self.stats["current_status"],
                "last_defect": self.stats["last_defect"],
                "history": list(self.stats["history"]),
                "fps": round(self.fps, 1),
                "latency_ms": round(self.latency_ms, 1),
                "two_stage": self.two_stage,
                "conf_thresh": self.conf_thresh,
                "stainless_mode": self.stainless_mode
            }

    def reset_stats(self):
        with self.lock:
            self.stats["total_inspected"] = 0
            self.stats["total_ok"] = 0
            self.stats["total_ng"] = 0
            self.stats["current_status"] = "STANDBY"
            self.stats["last_defect"] = "None"
            self.stats["history"] = []
            self.is_current_counted = False
            self.last_recorded_status = None
            self.ok_streak = 0
            self.ng_streak = 0
        return True

    def export_csv_string(self):
        with self.lock:
            history_data = list(self.stats["history"])

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["No", "Waktu (Timestamp)", "Status (OK/NG)", "Confidence Score"])

        for item in history_data:
            writer.writerow([
                item.get("id", ""),
                item.get("timestamp", ""),
                item.get("status", ""),
                item.get("confidence", "")
            ])

        return output.getvalue()