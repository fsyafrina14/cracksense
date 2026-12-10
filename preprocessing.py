
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==================================
# 1. MEMBACA DATASET
# ==================================

folder = Path("dataset/image")

files = sorted(
    list(folder.glob("*.jpg")) +
    list(folder.glob("*.jpeg")) +
    list(folder.glob("*.png"))
)

if not files:
    raise FileNotFoundError(
        "Gambar tidak ditemukan! Periksa folder dataset/image"
    )

image = cv2.imread(str(files[0]))

if image is None:
    raise ValueError("Gambar gagal dibaca!")

print("Gambar yang diproses:", files[0].name)


# ==================================
# 2. GRAYSCALE
# ==================================

gray = cv2.cvtColor(
    image, cv2.COLOR_BGR2GRAY
)


# ==================================
# 3. CLAHE
# ==================================

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

enhanced = clahe.apply(gray)


# ==================================
# 4. GAUSSIAN BLUR
# ==================================

blur = cv2.GaussianBlur(
    enhanced, (5, 5), 0
)


# ==================================
# 5. CANNY EDGE DETECTION
# ==================================

edges = cv2.Canny(
    blur, 50, 150
)


# ==================================
# 6. OPERASI MORFOLOGI
# ==================================

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (3, 3)
)

morph = cv2.morphologyEx(
    edges,
    cv2.MORPH_CLOSE,
    kernel
)


# ==================================
# 7. MENAMPILKAN HASIL
# ==================================

images = [
    cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
    gray,
    enhanced,
    blur,
    edges,
    morph
]

titles = [
    "1. Gambar Asli",
    "2. Grayscale",
    "3. CLAHE",
    "4. Gaussian Blur",
    "5. Canny Edge Detection",
    "6. Morphological Closing"
]

plt.figure(figsize=(14, 8))

for i in range(len(images)):
    plt.subplot(2, 3, i + 1)

    if i == 0:
        plt.imshow(images[i])
    else:
        plt.imshow(images[i], cmap="gray")

    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()

# ==================================
# 8. MENYIMPAN HASIL
# ==================================

output_folder = Path("output")
output_folder.mkdir(exist_ok=True)

plt.savefig(
    output_folder / "hasil_preprocessing.png",
    dpi=150
)

plt.show()

print("Preprocessing berhasil!")
print("Hasil disimpan di output/hasil_preprocessing.png")
