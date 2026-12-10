# ============================================
# CRACKSENSE - FLASK BACKEND
# Image + Video + Live Camera + Dataset Evaluation
# ============================================

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_file,
)
from werkzeug.exceptions import RequestEntityTooLarge
from PIL import Image, UnidentifiedImageError
from pathlib import Path
from io import BytesIO
from scipy.io import loadmat

import base64
import re
import shutil
import subprocess
import threading
import time
import uuid

import cv2
import numpy as np
import pandas as pd

from detector import (
    deteksi_retakan,
    deteksi_retakan_realtime,
    evaluasi_prediksi,
    klasifikasi_tingkat,
)


# ============================================
# 1. KONFIGURASI
# ============================================

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

app.config["MAX_CONTENT_LENGTH"] = 120 * 1024 * 1024  # 120 MB total

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_PIXELS = 8_000_000

EVAL_DIR = BASE_DIR / "output" / "evaluasi"
CSV_PATH = EVAL_DIR / "hasil_evaluasi.csv"
VIDEO_DIR = BASE_DIR / "output" / "videos"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)

FFMPEG_BIN = shutil.which("ffmpeg")

VIDEO_JOBS = {}
VIDEO_JOBS_LOCK = threading.Lock()


# ============================================
# 2. JSON HELPERS
# ============================================

def to_json_safe(value):
    """Mengonversi tipe NumPy ke tipe standar Python untuk serialisasi JSON."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    return value


def json_response(data, status=200):
    return jsonify(to_json_safe(data)), status


def error_response(message, status=400):
    return json_response({"success": False, "error": str(message)}, status)


def parse_bool(value, default=False):
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


# ============================================
# 3. IMAGE ENCODE & LOAD HELPERS
# ============================================

def encode_image(image, fmt=".png", quality=85):
    params = []
    if fmt == ".jpg":
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        mime = "image/jpeg"
    else:
        mime = "image/png"

    success, buffer = cv2.imencode(fmt, image, params)
    if not success:
        raise ValueError("Gagal mengonversi gambar.")

    encoded = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def read_uploaded_bytes(file, limit=MAX_IMAGE_BYTES):
    data = file.read(limit + 1)
    if not data:
        raise ValueError("File yang diupload kosong.")
    if len(data) > limit:
        mb = limit // (1024 * 1024)
        raise ValueError(f"Ukuran file maksimal {mb} MB.")
    return data


def load_road_image(file):
    extension = Path(file.filename or "").suffix.lower()
    if extension not in (".jpg", ".jpeg", ".png", ".webp"):
        raise ValueError("Foto jalan harus berformat JPG, JPEG, PNG, atau WEBP.")

    raw = read_uploaded_bytes(file, limit=MAX_IMAGE_BYTES)
    with Image.open(BytesIO(raw)) as img:
        if img.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError("Isi file bukan gambar JPEG/PNG/WEBP yang valid.")

        width, height = img.size
        if width * height > MAX_PIXELS:
            # Perkecil proporsional agar tidak kehabisan memori pada Meijering
            scale = (MAX_PIXELS / float(width * height)) ** 0.5
            img = img.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.LANCZOS,
            )

        rgb = np.array(img.convert("RGB"))

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def decode_frame_bytes(raw_bytes):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("Frame kamera tidak dapat didekode.")
    return frame


# ============================================
# 4. GROUND TRUTH PARSER (.MAT & PNG/JPG)
# ============================================

def find_mat_mask(obj, expected_shape, depth=0):
    if depth > 12:
        return None

    preferred = [
        "Segmentation",
        "segmentation",
        "Mask",
        "mask",
        "GT",
        "gt",
        "groundTruth",
        "groundtruth",
    ]

    if isinstance(obj, dict):
        keys = [k for k in preferred if k in obj]
        keys += [
            k for k in obj.keys() if k not in keys and not k.startswith("__")
        ]
        for key in keys:
            found = find_mat_mask(obj[key], expected_shape, depth + 1)
            if found is not None:
                return found
        return None

    if hasattr(obj, "_fieldnames"):
        fields = [f for f in preferred if f in obj._fieldnames]
        fields += [f for f in obj._fieldnames if f not in fields]
        for field in fields:
            found = find_mat_mask(
                getattr(obj, field), expected_shape, depth + 1
            )
            if found is not None:
                return found
        return None

    if isinstance(obj, np.ndarray):
        if obj.dtype.names:
            fields = [f for f in preferred if f in obj.dtype.names]
            fields += [f for f in obj.dtype.names if f not in fields]
            for field in fields:
                found = find_mat_mask(obj[field], expected_shape, depth + 1)
                if found is not None:
                    return found

        if obj.dtype == object:
            for item in obj.flat:
                found = find_mat_mask(item, expected_shape, depth + 1)
                if found is not None:
                    return found
            return None

        if (
            obj.ndim == 2
            and obj.shape == expected_shape
            and np.issubdtype(obj.dtype, np.number)
        ):
            return obj

    return None


def load_ground_truth(file, expected_shape, invert=False):
    extension = Path(file.filename or "").suffix.lower()
    if extension not in (".png", ".jpg", ".jpeg", ".mat"):
        raise ValueError("Ground truth harus PNG, JPG, JPEG, atau MAT.")

    raw = read_uploaded_bytes(file, limit=MAX_IMAGE_BYTES)

    if extension == ".mat":
        try:
            mat = loadmat(
                BytesIO(raw),
                struct_as_record=False,
                squeeze_me=True,
            )
        except (ValueError, TypeError, NotImplementedError) as exc:
            raise ValueError(
                "File MAT tidak dapat dibaca. Gunakan file MAT standar atau PNG."
            ) from exc

        array = find_mat_mask(mat, expected_shape)
        if array is None:
            raise ValueError(
                "Mask ground truth tidak ditemukan di file MAT, atau dimensinya "
                "tidak cocok dengan foto."
            )

        arr = np.asarray(array)
        unique_vals = np.unique(arr)
        # Format CrackForest Dataset: 1 = background, 2 = retakan
        if 2 in unique_vals and 0 not in unique_vals:
            mask = arr == 2
        else:
            mask = arr > 0
    else:
        with Image.open(BytesIO(raw)) as img:
            if img.format not in ("JPEG", "PNG"):
                raise ValueError("Ground truth bukan gambar valid.")
            width, height = img.size
            if (height, width) != expected_shape:
                raise ValueError(
                    "Resolusi ground truth harus sama dengan resolusi foto jalan."
                )
            gray = np.array(img.convert("L"))
        mask = gray > 127

    if invert:
        mask = ~mask

    return mask.astype(np.uint8) * 255


# ============================================
# 5. HALAMAN UTAMA & CONTOH DATASET
# ============================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/samples", methods=["GET"])
def list_samples():
    """Daftar gambar contoh dari dataset lokal untuk demo presentasi cepat."""
    samples = []

    tambahan_dir = BASE_DIR / "dataset-tambahan"
    if tambahan_dir.is_dir():
        for p in sorted(tambahan_dir.glob("*.jp*g"))[:6]:
            samples.append(
                {
                    "group": "tambahan",
                    "name": p.name,
                    "label": f"Jalan Lapangan ({p.stem})",
                    "use_roi": True,
                    "url": f"/api/samples/tambahan/{p.name}",
                }
            )

    cfd_dir = BASE_DIR / "dataset" / "image"
    if cfd_dir.is_dir():
        for p in sorted(cfd_dir.glob("*.jpg"))[:4]:
            samples.append(
                {
                    "group": "cfd",
                    "name": p.name,
                    "label": f"CrackForest ({p.stem})",
                    "use_roi": False,
                    "url": f"/api/samples/cfd/{p.name}",
                }
            )

    return json_response({"success": True, "samples": samples})


@app.route("/api/samples/<group>/<filename>", methods=["GET"])
def get_sample(group, filename):
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", filename):
        return error_response("Nama file contoh tidak valid.")

    if group == "tambahan":
        folder = BASE_DIR / "dataset-tambahan"
    elif group == "cfd":
        folder = BASE_DIR / "dataset" / "image"
    else:
        return error_response("Grup contoh tidak valid.", 404)

    path = (folder / filename).resolve()
    if not str(path).startswith(str(folder.resolve())) or not path.is_file():
        return error_response("File contoh tidak ditemukan.", 404)

    return send_file(path)


# ============================================
# 6. API DETEKSI GAMBAR STATIS & EVALUASI LANGSUNG
# ============================================

@app.route("/api/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return error_response("Upload foto jalan terlebih dahulu.")

    image_file = request.files["image"]
    if not image_file.filename:
        return error_response("Belum ada foto dipilih.")

    mode = request.form.get("mode", "automatic")
    if mode not in ("automatic", "evaluation"):
        return error_response("Mode analisis tidak valid.")

    method = request.form.get("method", "meijering")
    if method not in ("meijering", "fast_classical"):
        return error_response("Metode pengolahan citra tidak valid.")

    gt_file = None
    if mode == "evaluation":
        gt_file = request.files.get("ground_truth")
        if gt_file is None or not gt_file.filename:
            return error_response(
                "Upload ground truth untuk menggunakan mode evaluasi."
            )

    try:
        percentile = int(request.form.get("percentile", 98))
        min_area = int(request.form.get("min_area", 20))
        roi_top = float(request.form.get("roi_top", 0.42))
    except (TypeError, ValueError):
        return error_response("Parameter tidak valid.")

    if not 90 <= percentile <= 99:
        return error_response("Selektivitas harus antara 90-99.")
    if not 1 <= min_area <= 200:
        return error_response("Minimum luas komponen harus 1-200.")
    if not 0.15 <= roi_top <= 0.75:
        return error_response("Batas atas ROI harus antara 0.15-0.75.")

    use_roi = parse_bool(request.form.get("use_roi"), default=False)
    draw_boxes = parse_bool(request.form.get("draw_boxes"), default=True)

    try:
        image = load_road_image(image_file)
        height, width = image.shape[:2]

        hasil = deteksi_retakan(
            image,
            percentile=percentile,
            min_area=min_area,
            use_roi=use_roi,
            roi_top=roi_top,
            draw_boxes=draw_boxes,
            method=method,
        )

        stats = {
            "pixels": int(hasil["pixels"]),
            "total": int(hasil["total"]),
            "percentage": float(hasil["percentage"]),
            "width": int(width),
            "height": int(height),
            "jumlah_retakan": int(hasil["jumlah_retakan"]),
            "jumlah_segmen": int(hasil["jumlah_segmen"]),
            "panjang_total_px": int(hasil["panjang_total_px"]),
            "panjang_terpanjang_px": int(hasil["panjang_terpanjang_px"]),
            "luas_segmen_terbesar": int(hasil["luas_segmen_terbesar"]),
            "processing_time_s": float(hasil["processing_time_s"]),
            "method_label": str(hasil["method_label"]),
            "use_roi": bool(use_roi),
            "boxes": hasil["boxes"],
            "tingkat_keretakan": str(hasil["tingkat_keretakan"]),
            "warna_tingkat": str(hasil["warna_tingkat"]),
            "keterangan_keretakan": str(hasil["keterangan_keretakan"]),
        }

        images = {
            "original": encode_image(image, ".jpg", 90),
            "grayscale": encode_image(hasil["gray"], ".jpg", 88),
            "meijering": encode_image(hasil["response"], ".jpg", 88),
            "threshold": encode_image(hasil["binary"], ".png"),
            "mask": encode_image(hasil["mask"], ".png"),
            "skeleton": encode_image(hasil["skeleton"], ".png"),
            "result": encode_image(hasil["result"], ".png"),
        }

        response_data = {
            "success": True,
            "mode": str(mode),
            "stats": stats,
            "images": images,
            "evaluation": None,
        }

        if mode == "evaluation":
            invert_gt = parse_bool(request.form.get("invert_gt"), default=False)
            gt = load_ground_truth(
                gt_file,
                expected_shape=(height, width),
                invert=invert_gt,
            )
            evaluated = evaluasi_prediksi(image, hasil["mask"], gt)

            response_data["evaluation"] = {
                "tp": int(evaluated["tp"]),
                "fp": int(evaluated["fp"]),
                "fn": int(evaluated["fn"]),
                "tn": int(evaluated["tn"]),
                "precision": float(evaluated["precision"]),
                "recall": float(evaluated["recall"]),
                "f1_score": float(evaluated["f1_score"]),
                "iou": float(evaluated["iou"]),
                "mse": float(evaluated["mse"]),
                "both_empty": bool(evaluated["both_empty"]),
            }

            images["ground_truth"] = encode_image(gt, ".png")
            images["evaluation_overlay"] = encode_image(
                evaluated["overlay"], ".png"
            )
            images["classification_mask"] = encode_image(
                evaluated["classification_mask"], ".png"
            )

        return json_response(response_data)

    except (
        ValueError,
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as exc:
        return error_response(str(exc))
    except Exception:
        app.logger.exception("Error saat mendeteksi / mengevaluasi gambar")
        return error_response(
            "Pemrosesan gagal. Periksa log terminal Flask.", 500
        )


# ============================================
# 7. API REAL-TIME KAMERA (FRAME STREAMING)
# ============================================

@app.route("/api/detect_frame", methods=["POST"])
def detect_frame():
    """
    Menerima 1 frame JPEG dari kamera browser (getUserMedia),
    menjalankan pipeline pengolahan citra klasik cepat, dan mengembalikan
    frame teranotasi bounding box + statistik real-time.
    """
    if "frame" not in request.files:
        return error_response("Frame kamera tidak ditemukan.")

    try:
        raw = read_uploaded_bytes(request.files["frame"], limit=4 * 1024 * 1024)
        frame = decode_frame_bytes(raw)

        percentile = int(np.clip(int(request.form.get("percentile", 97)), 90, 99))
        min_area = int(np.clip(int(request.form.get("min_area", 25)), 5, 200))
        roi_top = float(np.clip(float(request.form.get("roi_top", 0.40)), 0.15, 0.75))
        use_roi = parse_bool(request.form.get("use_roi"), default=True)
        draw_boxes = parse_bool(request.form.get("draw_boxes"), default=True)
        min_response = int(
            np.clip(int(request.form.get("min_response", 18)), 5, 60)
        )

        hasil = deteksi_retakan_realtime(
            frame,
            percentile=percentile,
            min_area=min_area,
            use_roi=use_roi,
            roi_top=roi_top,
            draw_boxes=draw_boxes,
            max_width=640,
            min_response=min_response,
        )

        return json_response(
            {
                "success": True,
                "frame": encode_image(hasil["result"], ".jpg", quality=78),
                "stats": {
                    "pixels": hasil["pixels"],
                    "total": hasil["total"],
                    "percentage": hasil["percentage"],
                    "jumlah_retakan": hasil["jumlah_retakan"],
                    "tingkat_keretakan": hasil["tingkat_keretakan"],
                    "warna_tingkat": hasil["warna_tingkat"],
                    "keterangan_keretakan": hasil["keterangan_keretakan"],
                    "processing_ms": hasil["processing_ms"],
                    "width": hasil["width"],
                    "height": hasil["height"],
                    "boxes": hasil["boxes"],
                },
            }
        )
    except ValueError as exc:
        return error_response(str(exc))
    except Exception:
        app.logger.exception("Error saat memproses frame kamera real-time")
        return error_response("Pemrosesan frame kamera gagal.", 500)


# ============================================
# 8. API ANALISIS VIDEO (BACKGROUND JOB + H.264)
# ============================================

def _cleanup_old_videos(max_keep=12):
    """Hapus file video sementara lama agar folder output tidak membengkak."""
    try:
        files = sorted(
            VIDEO_DIR.glob("*.mp4"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in files[max_keep:]:
            old.unlink(missing_ok=True)
    except OSError as exc:
        app.logger.debug("Gagal membersihkan video sementara lama: %s", exc)


def _transcode_h264(src_path, dst_path):
    """Konversi video output OpenCV ke H.264 yuv420p agar diputar mulus di browser."""
    if not FFMPEG_BIN:
        shutil.move(str(src_path), str(dst_path))
        return False

    cmd = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(src_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(dst_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=180,
            check=False,
        )
        if res.returncode == 0 and dst_path.is_file() and dst_path.stat().st_size > 0:
            src_path.unlink(missing_ok=True)
            return True
    except Exception:
        app.logger.warning("Transcode ffmpeg gagal, fallback ke MP4 OpenCV.")

    shutil.move(str(src_path), str(dst_path))
    return False


def _run_video_job(job_id, input_path, params):
    t_start = time.perf_counter()
    raw_out = VIDEO_DIR / f"{job_id}_raw.mp4"
    final_out = VIDEO_DIR / f"{job_id}_annotated.mp4"

    cap = None
    writer = None
    try:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError("File video tidak dapat dibuka oleh OpenCV.")

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 1.0 or src_fps > 120.0:
            src_fps = 24.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if orig_w <= 0 or orig_h <= 0:
            raise ValueError("Dimensi video tidak valid.")

        # Target lebar maksimal 720px agar pemrosesan cepat dan tajam
        max_w = 720
        if orig_w > max_w:
            scale = max_w / float(orig_w)
            out_w = int(round(orig_w * scale))
            out_h = int(round(orig_h * scale))
        else:
            out_w, out_h = orig_w, orig_h

        # Pastikan genap untuk encoder H.264
        out_w -= out_w % 2
        out_h -= out_h % 2

        # Sampling frame bila FPS sumber tinggi (> 16 FPS) agar cepat namun mulus
        step = max(1, int(round(src_fps / 15.0)))
        out_fps = max(5.0, round(src_fps / step, 2))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out), fourcc, out_fps, (out_w, out_h))
        if not writer.isOpened():
            raise RuntimeError("Gagal membuat VideoWriter untuk output video.")

        percentages = []
        box_counts = []
        pixel_counts = []
        severity_tally = {
            "Tidak Terdeteksi": 0,
            "Ringan": 0,
            "Sedang": 0,
            "Tinggi": 0,
        }
        timeline = []
        peak_pct = -1.0
        peak_frame_img = None
        peak_timestamp = 0.0
        peak_boxes = 0
        peak_pixels = 0

        frame_idx = 0
        analyzed = 0
        max_analyzed_frames = 900  # Batas aman ~60 detik @ 15fps

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0 and analyzed < max_analyzed_frames:
                resized = (
                    cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    if (frame.shape[1] != out_w or frame.shape[0] != out_h)
                    else frame
                )

                hasil = deteksi_retakan_realtime(
                    resized,
                    percentile=params["percentile"],
                    min_area=params["min_area"],
                    use_roi=params["use_roi"],
                    roi_top=params["roi_top"],
                    draw_boxes=params["draw_boxes"],
                    max_width=out_w,
                    min_response=params["min_response"],
                )

                annotated = hasil["result"]
                if annotated.shape[1] != out_w or annotated.shape[0] != out_h:
                    annotated = cv2.resize(annotated, (out_w, out_h))

                # HUD ringkas di pojok kiri atas frame video
                t_sec = round(frame_idx / src_fps, 2)
                hud_text = (
                    f"CrackSense | t={t_sec:05.2f}s | "
                    f"Retakan: {hasil['jumlah_retakan']} | "
                    f"Area: {hasil['percentage']:.2f}% | "
                    f"{hasil['tingkat_keretakan']}"
                )
                cv2.rectangle(annotated, (8, 8), (min(out_w - 8, 560), 36), (26, 14, 18), -1)
                cv2.putText(
                    annotated,
                    hud_text,
                    (16, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (245, 245, 245),
                    1,
                    cv2.LINE_AA,
                )

                writer.write(annotated)

                pct = float(hasil["percentage"])
                n_boxes = int(hasil["jumlah_retakan"])
                px = int(hasil["pixels"])
                sev = hasil["tingkat_keretakan"]

                percentages.append(pct)
                box_counts.append(n_boxes)
                pixel_counts.append(px)
                severity_tally[sev] = severity_tally.get(sev, 0) + 1

                timeline.append(
                    {
                        "t": t_sec,
                        "percentage": pct,
                        "boxes": n_boxes,
                        "severity": sev,
                    }
                )

                if pct > peak_pct:
                    peak_pct = pct
                    peak_frame_img = annotated.copy()
                    peak_timestamp = t_sec
                    peak_boxes = n_boxes
                    peak_pixels = px

                analyzed += 1

                if total_frames > 0 and analyzed % 4 == 0:
                    prog = min(90, int(frame_idx / float(total_frames) * 90))
                    with VIDEO_JOBS_LOCK:
                        if job_id in VIDEO_JOBS:
                            VIDEO_JOBS[job_id]["progress"] = prog
                            VIDEO_JOBS[job_id]["analyzed_frames"] = analyzed

            frame_idx += 1

        cap.release()
        cap = None
        writer.release()
        writer = None

        if analyzed == 0:
            raise ValueError("Tidak ada frame yang berhasil dibaca dari video.")

        with VIDEO_JOBS_LOCK:
            if job_id in VIDEO_JOBS:
                VIDEO_JOBS[job_id]["progress"] = 93
                VIDEO_JOBS[job_id]["stage"] = "Mengenkode video H.264..."

        _transcode_h264(raw_out, final_out)
        _cleanup_old_videos()

        avg_pct = round(float(np.mean(percentages)), 2)
        max_pct = round(float(np.max(percentages)), 2)
        avg_boxes = round(float(np.mean(box_counts)), 1)
        max_boxes = int(np.max(box_counts))
        avg_px = int(round(float(np.mean(pixel_counts))))
        frames_with_cracks = sum(1 for c in box_counts if c > 0)
        duration_s = round(frame_idx / src_fps, 2)
        processing_s = round(time.perf_counter() - t_start, 2)

        # Klasifikasi keseluruhan video berdasarkan kombinasi rata-rata & puncak
        overall_ref_pct = round(avg_pct * 0.65 + max_pct * 0.35, 2)
        overall_label, overall_color, overall_desc = klasifikasi_tingkat(
            1 if frames_with_cracks > 0 else 0,
            overall_ref_pct,
        )

        # Downsample timeline bila terlalu rapat untuk grafik SVG
        if len(timeline) > 80:
            idxs = np.linspace(0, len(timeline) - 1, 80, dtype=int)
            timeline_compact = [timeline[i] for i in idxs]
        else:
            timeline_compact = timeline

        peak_b64 = (
            encode_image(peak_frame_img, ".jpg", quality=86)
            if peak_frame_img is not None
            else None
        )

        with VIDEO_JOBS_LOCK:
            VIDEO_JOBS[job_id].update(
                {
                    "status": "done",
                    "progress": 100,
                    "stage": "Selesai",
                    "output_path": str(final_out),
                    "video_url": f"/api/video/stream/{job_id}",
                    "download_url": f"/api/video/download/{job_id}",
                    "peak_frame_image": peak_b64,
                    "timeline": timeline_compact,
                    "summary": {
                        "duration_s": duration_s,
                        "src_fps": round(src_fps, 1),
                        "out_fps": out_fps,
                        "width": out_w,
                        "height": out_h,
                        "analyzed_frames": analyzed,
                        "frames_with_cracks": frames_with_cracks,
                        "avg_percentage": avg_pct,
                        "max_percentage": max_pct,
                        "avg_boxes": avg_boxes,
                        "max_boxes": max_boxes,
                        "avg_pixels": avg_px,
                        "peak_timestamp_s": peak_timestamp,
                        "peak_boxes": peak_boxes,
                        "peak_pixels": peak_pixels,
                        "severity_tally": severity_tally,
                        "tingkat_keretakan": overall_label,
                        "warna_tingkat": overall_color,
                        "keterangan_keretakan": overall_desc,
                        "processing_time_s": processing_s,
                    },
                }
            )

    except Exception as exc:
        app.logger.exception("Gagal memproses video %s", job_id)
        with VIDEO_JOBS_LOCK:
            if job_id in VIDEO_JOBS:
                VIDEO_JOBS[job_id]["status"] = "error"
                VIDEO_JOBS[job_id]["error"] = str(exc)
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        try:
            input_path.unlink(missing_ok=True)
        except OSError as exc:
            app.logger.debug("Gagal menghapus video input sementara: %s", exc)
        try:
            if raw_out.exists():
                raw_out.unlink(missing_ok=True)
        except OSError as exc:
            app.logger.debug("Gagal menghapus video raw sementara: %s", exc)


@app.route("/api/video/analyze", methods=["POST"])
def video_analyze():
    if "video" not in request.files:
        return error_response("Upload file video jalan terlebih dahulu.")

    video_file = request.files["video"]
    if not video_file.filename:
        return error_response("Belum ada file video dipilih.")

    ext = Path(video_file.filename).suffix.lower()
    if ext not in (".mp4", ".webm", ".avi", ".mov", ".mkv"):
        return error_response(
            "Format video harus MP4, WEBM, AVI, MOV, atau MKV."
        )

    try:
        percentile = int(np.clip(int(request.form.get("percentile", 97)), 90, 99))
        min_area = int(np.clip(int(request.form.get("min_area", 25)), 5, 200))
        roi_top = float(np.clip(float(request.form.get("roi_top", 0.42)), 0.15, 0.75))
        min_response = int(
            np.clip(int(request.form.get("min_response", 18)), 5, 60)
        )
    except (TypeError, ValueError):
        return error_response("Parameter video tidak valid.")

    params = {
        "percentile": percentile,
        "min_area": min_area,
        "use_roi": parse_bool(request.form.get("use_roi"), default=True),
        "roi_top": roi_top,
        "draw_boxes": parse_bool(request.form.get("draw_boxes"), default=True),
        "min_response": min_response,
    }

    job_id = uuid.uuid4().hex[:12]
    input_path = VIDEO_DIR / f"{job_id}_input{ext}"

    try:
        raw_bytes = read_uploaded_bytes(video_file, limit=MAX_VIDEO_BYTES)
        input_path.write_bytes(raw_bytes)
    except ValueError as exc:
        return error_response(str(exc))

    with VIDEO_JOBS_LOCK:
        VIDEO_JOBS[job_id] = {
            "job_id": job_id,
            "status": "processing",
            "progress": 2,
            "stage": "Menganalisis frame video...",
            "analyzed_frames": 0,
            "error": None,
        }

    worker = threading.Thread(
        target=_run_video_job,
        args=(job_id, input_path, params),
        daemon=True,
    )
    worker.start()

    return json_response(
        {"success": True, "job_id": job_id, "status": "processing"},
        status=202,
    )


@app.route("/api/video/status/<job_id>", methods=["GET"])
def video_status(job_id):
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        return error_response("ID pekerjaan video tidak valid.")

    with VIDEO_JOBS_LOCK:
        job = VIDEO_JOBS.get(job_id)
        if not job:
            return error_response("Pekerjaan analisis video tidak ditemukan.", 404)
        payload = {k: v for k, v in job.items() if k != "output_path"}

    return json_response({"success": True, **payload})


@app.route("/api/video/stream/<job_id>", methods=["GET"])
def video_stream(job_id):
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        return error_response("ID video tidak valid.")

    path = VIDEO_DIR / f"{job_id}_annotated.mp4"
    if not path.is_file():
        return error_response("File video hasil tidak ditemukan.", 404)

    return send_file(path, mimetype="video/mp4", conditional=True)


@app.route("/api/video/download/<job_id>", methods=["GET"])
def video_download(job_id):
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        return error_response("ID video tidak valid.")

    path = VIDEO_DIR / f"{job_id}_annotated.mp4"
    if not path.is_file():
        return error_response("File video hasil tidak ditemukan.", 404)

    return send_file(
        path,
        mimetype="video/mp4",
        as_attachment=True,
        download_name=f"cracksense_video_{job_id}.mp4",
    )


# ============================================
# 9. API EVALUASI DATASET CRACKFOREST
# ============================================

@app.route("/api/evaluation", methods=["GET"])
def evaluation():
    if not CSV_PATH.is_file():
        return error_response("hasil_evaluasi.csv tidak ditemukan.", 404)

    try:
        df = pd.read_csv(CSV_PATH)
        required = ["gambar", "precision", "recall", "f1_score", "iou"]

        if df.empty or not all(col in df.columns for col in required):
            return error_response("Format kolom CSV tidak sesuai.")

        for key in required[1:]:
            df[key] = pd.to_numeric(df[key], errors="coerce")

        df = df.dropna(subset=required)
        if df.empty:
            return error_response("Tidak ada data evaluasi valid.")

        averages = {
            key: round(float(df[key].mean()) * 100, 2) for key in required[1:]
        }

        rows = [
            {
                "gambar": str(row["gambar"]),
                "precision": round(float(row["precision"]) * 100, 2),
                "recall": round(float(row["recall"]) * 100, 2),
                "f1_score": round(float(row["f1_score"]) * 100, 2),
                "iou": round(float(row["iou"]) * 100, 2),
            }
            for _, row in df.iterrows()
        ]

        best = df.loc[df["f1_score"].idxmax()]
        worst = df.loc[df["f1_score"].idxmin()]

        return json_response(
            {
                "success": True,
                "count": int(len(rows)),
                "averages": averages,
                "rows": rows,
                "best": {
                    "gambar": str(best["gambar"]),
                    "f1": round(float(best["f1_score"]) * 100, 2),
                },
                "worst": {
                    "gambar": str(worst["gambar"]),
                    "f1": round(float(worst["f1_score"]) * 100, 2),
                },
            }
        )
    except Exception:
        app.logger.exception("Gagal membaca evaluasi dataset")
        return error_response("Data evaluasi gagal dibaca.", 500)


@app.route("/api/evaluation/image/<stem>")
def evaluation_image(stem):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", stem):
        return error_response("Nama gambar tidak valid.")

    path = EVAL_DIR / f"{stem}_evaluasi.png"
    if not path.is_file():
        return error_response("Gambar evaluasi tidak ditemukan.", 404)

    return send_file(path, mimetype="image/png")


# ============================================
# 10. ERROR HANDLER & ENTRYPOINT
# ============================================

@app.errorhandler(RequestEntityTooLarge)
def too_large(error):
    return error_response("Total ukuran upload maksimal 120 MB.", 413)


if __name__ == "__main__":
    print("=" * 60)
    print("CRACKSENSE - SMART ROAD MONITORING (CLASSICAL DIP)")
    print("http://127.0.0.1:5000")
    print("FFmpeg H.264:", "TERSEDIA" if FFMPEG_BIN else "FALLBACK OPENCV")
    print("=" * 60)

    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
