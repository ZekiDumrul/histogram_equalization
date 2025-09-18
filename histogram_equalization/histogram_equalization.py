import cv2
import numpy as np
import matplotlib.pyplot as plt

# Görüntüyü yükle
img_path = r"C:\Users\Zeki\Desktop\resim\monaLisa.webp"
image = cv2.imread(img_path)

if image is None:
    print("Görsel yüklenemedi")
    exit()

  
# Griye çevir
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Histogram hesaplama
histogram = cv2.calcHist([gray], [0], None, [256], [0, 256])

# Histogram eşitleme
his_equ = cv2.equalizeHist(gray)

# Eşitlenmiş histogram hesapla
hist_equ_cal = cv2.calcHist([his_equ], [0], None, [256], [0, 256])

# subplot oluşturma
fig, axs = plt.subplots(2, 2, figsize=(12, 8))

# Gray  görüntü
axs[0, 0].imshow(gray, cmap='gray')
axs[0, 0].set_title("Orijinal (Gray)")
axs[0, 0].axis('off')

# Eşitlenmiş görüntü
axs[0, 1].imshow(his_equ, cmap='gray')
axs[0, 1].set_title("Eşitlenmiş Görüntü")
axs[0, 1].axis('off')

# Orijinal histogram
axs[1, 0].plot(histogram, color='black')
axs[1, 0].set_title("Orijinal Histogram")
axs[1, 0].set_xlim([0, 256])
axs[1, 0].set_xlabel("Piksel Değeri")
axs[1, 0].set_ylabel("Frekans")

# Eşitlenmiş histogram
axs[1, 1].plot(hist_equ_cal , color='black')
axs[1, 1].set_title("Eşitlenmiş Histogram")
axs[1, 1].set_xlim([0, 256])
axs[1, 1].set_xlabel("Piksel Değeri")
axs[1, 1].set_ylabel("Frekans")

plt.tight_layout()
plt.show()
