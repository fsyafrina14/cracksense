# ============================================
# CRACKSENSE - CLASSICAL IMAGE PROCESSING ENGINE
# Dual-Mode: Meijering Ridge V8 & Fast OpenCV Classical
# ============================================

import time
import cv2
import numpy as np
from skimage.filters import meijering
from skimage.morphology import skeletonize


# ============================================
# 1. ROAD ROI (REGION OF INTEREST)
# ============================================

def buat_road_roi_mask(shape, top_ratio=0.42):
    """
    Membuat mask trapesium area permukaan jalan (bagian bawah frame)
    agar langit, pepohonan, kendaraan jauh, dan trotoar tidak ikut
    terdeteksi sebagai retakan pada sudut kamera perspektif.
    """
    h, w = shape[:2]
    top_ratio = float(np.clip(top_ratio, 0.15, 0.75))
    y_top = int(h * top_ratio)

    polygon = np.array(
        [
            [int(w * 0.02), h - 1],
            [int(w * 0.20), y_top],
            [int(w * 0.80), y_top],
            [int(w * 0.98), h - 1],
        ],
        dtype=np.int32,
    )

    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [polygon], 255)
    return roi_mask, polygon


# ============================================
# 2. KLASIFIKASI TINGKAT KERETAKAN
# ============================================

def klasifikasi_tingkat(pixels, percentage):
    """
    Mengklasifikasikan estimasi tingkat keretakan berdasarkan proporsi
    area kandidat retakan terhadap area analisis.
    """
    if pixels == 0:
        return (
            "Tidak Terdeteksi",
            "neutral",
            (
                "Tidak ditemukan kandidat retakan dengan parameter saat ini. "
                "Hasil ini tidak menjamin permukaan jalan sepenuhnya bebas retakan."
            ),
        )
    if percentage <= 1.5:
        return (
            "Ringan",
            "light",
            (
                "Area kandidat retakan relatif kecil (<= 1,5% dari area analisis). "
                "Retakan bersifat minor atau terlokalisasi."
            ),
        )
    if percentage <= 4.0:
        return (
            "Sedang",
            "moderate",
            (
                "Area kandidat retakan berada pada rentang sedang (> 1,5% hingga 4,0%). "
                "Disarankan pemantauan lanjutan atau pemeliharaan preventif."
            ),
        )
    return (
        "Tinggi",
        "high",
        (
            "Area kandidat retakan melebihi 4,0% dari area analisis. "
            "Permukaan jalan menunjukkan indikasi kerusakan signifikan."
        ),
    )


def klasifikasi_kotak(area_px, ref_area):
    """Klasifikasi keparahan per bounding box retakan."""
    ratio = (area_px / ref_area * 100.0) if ref_area > 0 else 0.0
    if ratio >= 1.2 or area_px >= 2500:
        return "Tinggi"
    if ratio >= 0.45 or area_px >= 900:
        return "Sedang"
    return "Ringan"


# ============================================
# 3. CLUSTERING & BOUNDING BOX RETAKAN
# ============================================

def ekstrak_kotak_retakan(
    mask,
    ref_area=None,
    min_cluster_area=None,
    max_boxes=6,
):
    """
    Mengelompokkan segmen piksel retakan yang berdekatan menggunakan
    operasi morfologi (dilasi + closing) menjadi klaster retakan, lalu
    mengekstrak bounding box dan luas piksel aktual tiap retakan.
    """
    h, w = mask.shape[:2]
    if ref_area is None or ref_area <= 0:
        ref_area = h * w

    if np.count_nonzero(mask) == 0:
        return []

    if min_cluster_area is None:
        min_cluster_area = max(60, int(ref_area * 0.00045))

    # Skala kernel penggabungan menyesuaikan resolusi gambar
    merge_size = max(13, int(min(h, w) * 0.045))
    if merge_size % 2 == 0:
        merge_size += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (merge_size, merge_size)
    )
    clustered = cv2.dilate(mask, kernel, iterations=1)
    clustered = cv2.morphologyEx(clustered, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        clustered, connectivity=8
    )

    candidates = []
    pad = max(5, int(min(h, w) * 0.01))

    for i in range(1, num_labels):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])

        # Hitung piksel retakan asli di dalam klaster ini
        roi_mask_slice = mask[y : y + bh, x : x + bw]
        roi_label_slice = labels[y : y + bh, x : x + bw]
        actual_area = int(
            np.count_nonzero((roi_mask_slice > 0) & (roi_label_slice == i))
        )

        if actual_area < min_cluster_area:
            continue

        # Perkecil bounding box pas ke piksel retakan asli + padding tipis
        ys, xs = np.where((roi_mask_slice > 0) & (roi_label_slice == i))
        if len(xs) == 0:
            continue

        x1 = max(0, x + int(xs.min()) - pad)
        y1 = max(0, y + int(ys.min()) - pad)
        x2 = min(w - 1, x + int(xs.max()) + pad)
        y2 = min(h - 1, y + int(ys.max()) + pad)

        candidates.append(
            {
                "x": int(x1),
                "y": int(y1),
                "w": int(x2 - x1),
                "h": int(y2 - y1),
                "area_px": actual_area,
                "severity": klasifikasi_kotak(actual_area, ref_area),
            }
        )

    candidates.sort(key=lambda item: item["area_px"], reverse=True)
    candidates = candidates[:max_boxes]

    for idx, box in enumerate(candidates, start=1):
        box["id"] = idx

    return candidates


def _rects_overlap(a, b, gap=4):
    return not (
        a[2] + gap <= b[0]
        or b[2] + gap <= a[0]
        or a[3] + gap <= b[1]
        or b[3] + gap <= a[1]
    )


# ============================================
# 4. VISUALISASI OVERLAY + BOUNDING BOX
# ============================================

def gambar_anotasi(
    image,
    mask,
    boxes,
    roi_polygon=None,
    draw_boxes=True,
    show_roi=False,
):
    """
    Merender hasil deteksi dengan overlay piksel retakan hijau cerah,
    kotak bounding box + label anti-tumpuk ('Retakan #N | A: X px'),
    dan panduan zona Road ROI bila aktif.
    """
    h, w = image.shape[:2]
    overlay = image.copy()

    # Overlay piksel retakan berwarna hijau terang (BGR)
    overlay[mask > 0] = (46, 204, 46)
    result = cv2.addWeighted(image, 0.52, overlay, 0.48, 0)

    # Panduan zona ROI jalan bila aktif
    if show_roi and roi_polygon is not None:
        roi_tint = result.copy()
        outside = np.ones((h, w), dtype=np.uint8) * 255
        cv2.fillPoly(outside, [roi_polygon], 0)
        roi_tint[outside > 0] = (roi_tint[outside > 0] * 0.55).astype(np.uint8)
        result = roi_tint
        cv2.polylines(
            result,
            [roi_polygon],
            isClosed=True,
            color=(215, 215, 215),
            thickness=max(1, int(min(h, w) * 0.0025)),
            lineType=cv2.LINE_AA,
        )

    if not draw_boxes or not boxes:
        return result

    scale = max(0.34, min(0.56, w / 1300.0))
    thickness = max(1, int(round(w / 480.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    severity_colors = {
        "Ringan": (42, 168, 56),    # Hijau
        "Sedang": (20, 148, 224),   # Amber
        "Tinggi": (44, 48, 208),    # Merah
    }

    # 1. Gambar semua kotak terlebih dahulu agar tidak menimpa label teks
    for box in boxes:
        x, y, bw, bh = box["x"], box["y"], box["w"], box["h"]
        color = severity_colors.get(box["severity"], (42, 168, 56))
        cv2.rectangle(
            result,
            (x, y),
            (x + bw, y + bh),
            color,
            max(2, thickness),
            lineType=cv2.LINE_AA,
        )

    # 2. Gambar label dari retakan terbesar (#1) dengan penghindaran tabrakan
    placed_labels = []
    for box in boxes:
        x, y, bw, bh = box["x"], box["y"], box["w"], box["h"]
        color = severity_colors.get(box["severity"], (42, 168, 56))

        line1 = f"Retakan #{box['id']}"
        line2 = f"A: {box['area_px']:,} px | {box['severity']}".replace(",", ".")

        (tw1, th1), _ = cv2.getTextSize(line1, font, scale, 1)
        (tw2, th2), _ = cv2.getTextSize(line2, font, scale * 0.88, 1)

        pad_x = 7
        pad_y = 5
        box_w = max(tw1, tw2) + pad_x * 2
        box_h = th1 + th2 + pad_y * 3

        # Kandidat posisi: atas-kiri, atas-kanan, bawah-kiri, bawah-kanan, dalam-atas
        cx_left = max(4, min(x, w - box_w - 4))
        cx_right = max(4, min(x + bw - box_w, w - box_w - 4))
        candidates_pos = [
            (cx_left, y - box_h - 4),
            (cx_right, y - box_h - 4),
            (cx_left, y + bh + 4),
            (cx_right, y + bh + 4),
            (cx_left, y + 4),
            (cx_right, y + 4),
        ]

        chosen = None
        for lx, ly in candidates_pos:
            lx = max(4, min(lx, w - box_w - 4))
            ly = max(4, min(ly, h - box_h - 4))
            rect = (lx, ly, lx + box_w, ly + box_h)
            if not any(_rects_overlap(rect, prev) for prev in placed_labels):
                chosen = rect
                break

        if chosen is None:
            # Jika penuh, geser ke bawah dari posisi teratas hingga tidak menabrak
            lx = cx_left
            ly = max(4, min(y - box_h - 4, h - box_h - 4))
            for step in range(8):
                cand_y = max(4, min(h - box_h - 4, ly + step * (box_h + 4)))
                rect = (lx, cand_y, lx + box_w, cand_y + box_h)
                if not any(_rects_overlap(rect, prev) for prev in placed_labels):
                    chosen = rect
                    break
            if chosen is None:
                chosen = (lx, ly, lx + box_w, ly + box_h)

        placed_labels.append(chosen)
        lx1, ly1, lx2, ly2 = chosen

        label_bg = result.copy()
        cv2.rectangle(label_bg, (lx1, ly1), (lx2, ly2), color, -1)
        result = cv2.addWeighted(label_bg, 0.88, result, 0.12, 0)

        cv2.putText(
            result,
            line1,
            (lx1 + pad_x, ly1 + pad_y + th1),
            font,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            result,
            line2,
            (lx1 + pad_x, ly1 + pad_y * 2 + th1 + th2),
            font,
            scale * 0.88,
            (245, 255, 245),
            1,
            cv2.LINE_AA,
        )

    return result


# ============================================
# 5. DETEKSI MODE CEPAT (KLASIK OPENCV - REALTIME/VIDEO)
# ============================================

def _fast_classical_core(
    image,
    percentile=97,
    min_area=25,
    use_roi=True,
    roi_top=0.42,
    min_response=16,
):
    """
    Inti pipeline pengolahan citra klasik berbasis OpenCV native:
    1. Konversi Grayscale & HSV (P04 Model Warna)
    2. Gaussian Filtering (P02 Spatial Filtering)
    3. CLAHE Contrast Enhancement (P03 Image Enhancement)
    4. Multi-scale Morphological Black-Hat (P10 Morfologi Citra)
    5. Penekanan marka jalan terang/glare via HSV
    6. Penerapan Road ROI
    7. Percentile + Floor Thresholding (P07 Segmentasi)
    8. Morphological Opening/Closing + Connected Components Area Filter
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Suppress marka jalan putih/kuning & pantulan langit via HSV (P04)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    bright_or_saturated = (hsv[:, :, 2] > 215) | (
        (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 120)
    )
    non_road_suppress = cv2.dilate(
        bright_or_saturated.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1,
    )

    # Spatial Filtering (P02) + Enhancement CLAHE (P03)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)

    # Multi-scale Morphological Black-Hat untuk menonjolkan retakan gelap tipis & sedang (P10)
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    bh_small = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, k_small)
    bh_large = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, k_large)
    response = cv2.max(bh_small, bh_large)

    # Buang respons pada marka jalan / pantulan cahaya
    response[non_road_suppress > 0] = 0

    roi_mask = None
    roi_polygon = None
    if use_roi:
        roi_mask, roi_polygon = buat_road_roi_mask((h, w), top_ratio=roi_top)
        response = cv2.bitwise_and(response, response, mask=roi_mask)
        roi_pixels = response[roi_mask > 0]
        ref_area = int(np.count_nonzero(roi_mask))
    else:
        roi_pixels = response.ravel()
        ref_area = int(h * w)

    # Thresholding adaptif berbasis persentil + ambang minimum respons
    binary = np.zeros((h, w), dtype=np.uint8)
    if roi_pixels.size > 0 and int(np.max(roi_pixels)) >= min_response:
        pct_val = float(np.percentile(roi_pixels, percentile))
        thresh = max(pct_val, float(min_response))
        binary[response >= thresh] = 255

    # Perbaikan Morfologi: hapus bintik aspal (Opening) + sambung celah retakan (Closing)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    # Filter komponen terhubung berdasarkan luas minimum & bentuk non-bulat ekstrem
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        cleaned, connectivity=8
    )
    mask = np.zeros_like(cleaned)
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        bbox_area = max(1, bw * bh)
        extent = area / bbox_area
        aspect = max(bw, bh) / max(1, min(bw, bh))
        # Tolak blok bayangan padat yang persegi/bulat penuh (bukan pola retakan)
        if extent > 0.78 and aspect < 1.5 and area > 250:
            continue
        mask[labels == i] = 255

    response_view = cv2.normalize(
        response, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    return {
        "gray": gray,
        "response_view": response_view,
        "binary": binary,
        "mask": mask,
        "roi_polygon": roi_polygon,
        "ref_area": ref_area,
    }


def deteksi_retakan_realtime(
    frame,
    percentile=97,
    min_area=25,
    use_roi=True,
    roi_top=0.42,
    draw_boxes=True,
    max_width=640,
    min_response=18,
):
    """
    Deteksi cepat untuk live camera & video berbasis OpenCV klasik.
    Memproses pada resolusi optimal lalu merender overlay & bounding box.
    """
    t0 = time.perf_counter()

    if frame is None or frame.size == 0:
        raise ValueError("Frame video/kamera kosong.")

    orig_h, orig_w = frame.shape[:2]
    scale = 1.0
    if orig_w > max_width:
        scale = max_width / float(orig_w)
        work = cv2.resize(
            frame,
            (int(orig_w * scale), int(orig_h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = frame

    scaled_min_area = max(8, int(round(min_area * (scale ** 2))))
    core = _fast_classical_core(
        work,
        percentile=percentile,
        min_area=scaled_min_area,
        use_roi=use_roi,
        roi_top=roi_top,
        min_response=min_response,
    )

    mask = core["mask"]
    ref_area = core["ref_area"]
    roi_polygon = core["roi_polygon"]

    boxes = ekstrak_kotak_retakan(
        mask,
        ref_area=ref_area,
        min_cluster_area=None,
        max_boxes=5,
    )

    pixels = int(np.count_nonzero(mask))
    percentage = round((pixels / ref_area * 100.0) if ref_area > 0 else 0.0, 2)
    tingkat, warna, keterangan = klasifikasi_tingkat(pixels, percentage)

    annotated = gambar_anotasi(
        work,
        mask,
        boxes,
        roi_polygon=roi_polygon,
        draw_boxes=draw_boxes,
        show_roi=use_roi,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "result": annotated,
        "mask": mask,
        "boxes": boxes,
        "pixels": pixels,
        "total": int(ref_area),
        "percentage": float(percentage),
        "jumlah_retakan": int(len(boxes)),
        "tingkat_keretakan": tingkat,
        "warna_tingkat": warna,
        "keterangan_keretakan": keterangan,
        "processing_ms": elapsed_ms,
        "width": int(work.shape[1]),
        "height": int(work.shape[0]),
    }


# ============================================
# 6. DETEKSI GAMBAR STATIS (MEIJERING V8 / FAST CLASSICAL)
# ============================================

def deteksi_retakan(
    image,
    percentile=98,
    min_area=20,
    use_roi=False,
    roi_top=0.42,
    draw_boxes=True,
    method="meijering",
):
    """
    Deteksi retakan pada gambar statis dengan pipeline lengkap 7 tahap:
    Original -> Grayscale -> Filter (Meijering V8 / Black-Hat) ->
    Threshold -> Mask Morfologi -> Skeleton -> Hasil Anotasi Bounding Box.
    """
    t0 = time.perf_counter()

    if image is None or image.size == 0:
        raise ValueError("Gambar tidak valid atau kosong.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Gambar harus memiliki tiga channel BGR.")

    h, w = image.shape[:2]

    if method == "fast_classical":
        core = _fast_classical_core(
            image,
            percentile=percentile,
            min_area=min_area,
            use_roi=use_roi,
            roi_top=roi_top,
            min_response=16,
        )
        gray = core["gray"]
        response_view = core["response_view"]
        binary = core["binary"]
        mask = core["mask"]
        roi_polygon = core["roi_polygon"]
        ref_area = core["ref_area"]
        method_label = "Fast Classical (CLAHE + Multi-scale Black-Hat)"
    else:
        # ========================================
        # MEIJERING RIDGE FILTER V8 (DEFAULT)
        # ========================================
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        roi_mask = None
        roi_polygon = None
        if use_roi:
            roi_mask, roi_polygon = buat_road_roi_mask((h, w), top_ratio=roi_top)
            ref_area = int(np.count_nonzero(roi_mask))
        else:
            ref_area = int(h * w)

        response = meijering(
            gray,
            sigmas=[2, 3, 4],
            black_ridges=True,
        )

        if roi_mask is not None:
            response = response * (roi_mask > 0)
            active_values = response[roi_mask > 0]
        else:
            active_values = response.ravel()

        binary = np.zeros_like(gray, dtype=np.uint8)
        if active_values.size > 0 and float(np.max(active_values)) > 0:
            threshold = float(np.percentile(active_values, percentile))
            binary[response >= threshold] = 255
            if roi_mask is not None:
                binary[roi_mask == 0] = 0

        # Filter komponen kecil
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        mask = np.zeros_like(binary, dtype=np.uint8)
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) >= min_area:
                mask[labels == i] = 255

        response_view = cv2.normalize(
            response, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        method_label = "Meijering Ridge Filter V8"

    # ========================================
    # STATISTIK SEGMEN & SKELETONIZATION
    # ========================================
    count, segment_labels, segment_stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    jumlah_segmen = int(count - 1)
    luas_segmen_terbesar = (
        int(segment_stats[1:, cv2.CC_STAT_AREA].max())
        if jumlah_segmen > 0
        else 0
    )

    skeleton = skeletonize(mask > 0)
    skeleton_view = skeleton.astype(np.uint8) * 255
    panjang_total_px = int(np.count_nonzero(skeleton))

    panjang_terpanjang_px = 0
    for i in range(1, count):
        panjang = int(np.count_nonzero(skeleton & (segment_labels == i)))
        if panjang > panjang_terpanjang_px:
            panjang_terpanjang_px = panjang

    # ========================================
    # BOUNDING BOX & VISUALISASI ANOTASI
    # ========================================
    boxes = ekstrak_kotak_retakan(
        mask,
        ref_area=ref_area,
        min_cluster_area=None,
        max_boxes=6,
    )

    result = gambar_anotasi(
        image,
        mask,
        boxes,
        roi_polygon=roi_polygon,
        draw_boxes=draw_boxes,
        show_roi=use_roi,
    )

    # ========================================
    # STATISTIK PIKSEL & TINGKAT KERETAKAN
    # ========================================
    pixels = int(np.count_nonzero(mask))
    total = int(ref_area)
    percentage = round(float(pixels / total * 100.0) if total > 0 else 0.0, 2)
    tingkat, warna, keterangan = klasifikasi_tingkat(pixels, percentage)

    elapsed_s = round(time.perf_counter() - t0, 2)

    return {
        "gray": gray,
        "response": response_view,
        "binary": binary,
        "mask": mask,
        "result": result,
        "skeleton": skeleton_view,
        "boxes": boxes,
        "method_label": method_label,
        "processing_time_s": float(elapsed_s),
        "pixels": int(pixels),
        "total": int(total),
        "percentage": float(percentage),
        "jumlah_retakan": int(len(boxes)),
        "jumlah_segmen": int(jumlah_segmen),
        "panjang_total_px": int(panjang_total_px),
        "panjang_terpanjang_px": int(panjang_terpanjang_px),
        "luas_segmen_terbesar": int(luas_segmen_terbesar),
        "tingkat_keretakan": str(tingkat),
        "warna_tingkat": str(warna),
        "keterangan_keretakan": str(keterangan),
    }


# ============================================
# 7. EVALUASI DENGAN GROUND TRUTH (+ MSE)
# ============================================

def evaluasi_prediksi(image, prediction_mask, ground_truth):
    """
    Membandingkan hasil deteksi dengan ground truth pada tingkat piksel:
    Precision, Recall, F1-Score, IoU, dan MSE (Mean Squared Error).

    Warna overlay:
        Hijau = True Positive
        Merah = False Positive
        Biru  = False Negative
    """
    if prediction_mask.shape != ground_truth.shape:
        raise ValueError("Ukuran prediksi dan ground truth harus sama.")

    pred = prediction_mask > 0
    gt = ground_truth > 0

    tp_mask = pred & gt
    fp_mask = pred & (~gt)
    fn_mask = (~pred) & gt
    tn_mask = (~pred) & (~gt)

    tp = int(np.count_nonzero(tp_mask))
    fp = int(np.count_nonzero(fp_mask))
    fn = int(np.count_nonzero(fn_mask))
    tn = int(np.count_nonzero(tn_mask))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    # Mean Squared Error antara mask biner [0, 1] (sesuai materi P05)
    mse = float(
        np.mean((pred.astype(np.float32) - gt.astype(np.float32)) ** 2)
    )

    both_empty = bool(
        np.count_nonzero(pred) == 0 and np.count_nonzero(gt) == 0
    )
    if both_empty:
        precision = 1.0
        recall = 1.0
        f1_score = 1.0
        iou = 1.0

    colors = image.copy()
    colors[tp_mask] = (0, 255, 0)
    colors[fp_mask] = (0, 0, 255)
    colors[fn_mask] = (255, 0, 0)

    overlay = cv2.addWeighted(image, 0.45, colors, 0.55, 0)

    classification_mask = np.zeros_like(image, dtype=np.uint8)
    classification_mask[tp_mask] = (0, 255, 0)
    classification_mask[fp_mask] = (0, 0, 255)
    classification_mask[fn_mask] = (255, 0, 0)

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": round(float(precision) * 100, 2),
        "recall": round(float(recall) * 100, 2),
        "f1_score": round(float(f1_score) * 100, 2),
        "iou": round(float(iou) * 100, 2),
        "mse": round(mse, 6),
        "both_empty": bool(both_empty),
        "overlay": overlay,
        "classification_mask": classification_mask,
    }
