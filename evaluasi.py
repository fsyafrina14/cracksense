
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import loadmat
from skimage.filters import meijering

# =====================================
# KONFIGURASI
# =====================================

IMAGE_DIR = Path("dataset/image")
GT_DIR = Path("dataset/groundTruth")
OUTPUT_DIR = Path("output/evaluasi")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PERCENTILE = 98
MIN_AREA = 20
JUMLAH_UJI = 30


# =====================================
# 1. DETEKSI RETAKAN (V8)
# =====================================

def deteksi_retakan(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    response = meijering(
        gray,
        sigmas=[2, 3, 4],
        black_ridges=True
    )

    threshold = np.percentile(
        response, PERCENTILE
    )

    binary = np.zeros_like(
        gray, dtype=np.uint8
    )

    binary[response >= threshold] = 255

    jumlah, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
    )

    mask = np.zeros_like(binary)

    for i in range(1, jumlah):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= MIN_AREA:
            mask[labels == i] = 255

    return mask


# =====================================
# 2. MEMBACA GROUND TRUTH .MAT
# =====================================

def cari_array(obj, shape):

    # Struktur MATLAB bisa bersarang
    if isinstance(obj, np.ndarray):

        if (
            obj.ndim == 2
            and obj.shape == shape
            and np.issubdtype(
                obj.dtype, np.number
            )
        ):
            return obj

        for item in obj.flat:
            hasil = cari_array(item, shape)
            if hasil is not None:
                return hasil

    if hasattr(obj, "_fieldnames"):
        for field in obj._fieldnames:
            hasil = cari_array(
                getattr(obj, field), shape
            )
            if hasil is not None:
                return hasil

    return None


def baca_ground_truth(path, shape):

    data = loadmat(
        str(path),
        squeeze_me=True,
        struct_as_record=False
    )

    if "groundTruth" not in data:
        raise ValueError(
            f"Variabel groundTruth tidak ada: {path}"
        )

    raw = cari_array(data["groundTruth"], shape)

    if raw is None:
        raise ValueError(
            f"Mask ground truth tidak terbaca: {path}"
        )

    nilai = np.unique(raw)

    # Format CFD: 1 = background, 2 = retakan
    if 2 in nilai:
        mask = (raw == 2)

    # Antisipasi ground truth biner 0/1
    elif set(nilai.tolist()).issubset({0, 1}):
        mask = (raw == 1)

    else:
        raise ValueError(
            f"Label tidak dikenali: {nilai}"
        )

    return mask.astype(np.uint8)


# =====================================
# 3. MENGHITUNG METRIK
# =====================================

def hitung_metrik(pred, gt):

    pred = pred > 0
    gt = gt > 0

    tp = np.sum(pred & gt)
    fp = np.sum(pred & ~gt)
    fn = np.sum(~pred & gt)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn else 0
    )

    return precision, recall, f1, iou


# =====================================
# 4. MEMPROSES SEMUA GAMBAR UJI
# =====================================

files = sorted(
    list(IMAGE_DIR.glob("*.jpg")) +
    list(IMAGE_DIR.glob("*.png"))
)

hasil = []

for path in files:

    if len(hasil) >= JUMLAH_UJI:
        break

    gt_path = GT_DIR / (path.stem + ".mat")

    if not gt_path.exists():
        print("Lewati, ground truth tidak ada:", path.name)
        continue

    image = cv2.imread(str(path))

    if image is None:
        print("Gambar gagal dibaca:", path.name)
        continue

    pred = deteksi_retakan(image)

    try:
        gt = baca_ground_truth(
            gt_path, pred.shape
        )
    except ValueError as e:
        print("Lewati:", e)
        continue

    p, r, f1, iou = hitung_metrik(
        pred, gt
    )

    hasil.append({
        "gambar": path.name,
        "precision": p,
        "recall": r,
        "f1_score": f1,
        "iou": iou
    })

    # Visualisasi:
    # hijau = deteksi benar
    # merah = deteksi palsu
    # biru = retakan yang terlewat
    visual = image.copy()

    pred_bool = pred > 0
    gt_bool = gt > 0

    visual[pred_bool & gt_bool] = (0, 255, 0)
    visual[pred_bool & ~gt_bool] = (0, 0, 255)
    visual[~pred_bool & gt_bool] = (255, 0, 0)

    cv2.imwrite(
        str(OUTPUT_DIR / f"{path.stem}_evaluasi.png"),
        visual
    )

    print(
        f"{path.name} | "
        f"Precision: {p:.3f} | "
        f"Recall: {r:.3f} | "
        f"F1: {f1:.3f} | "
        f"IoU: {iou:.3f}"
    )


# =====================================
# 5. MENYIMPAN HASIL EVALUASI
# =====================================

if not hasil:
    raise RuntimeError(
        "Tidak ada pasangan gambar dan "
        "ground truth yang berhasil dievaluasi. "
        "Periksa dataset/groundTruth."
    )

df = pd.DataFrame(hasil)

df.to_csv(
    OUTPUT_DIR / "hasil_evaluasi.csv",
    index=False
)

print("\n===== RATA-RATA EVALUASI =====")
print(
    df[["precision", "recall", "f1_score", "iou"]]
    .mean()
    .round(4)
)

print("\nJumlah gambar diuji:", len(df))
print("Hasil tersimpan di output/evaluasi/")
