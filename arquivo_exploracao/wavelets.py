import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from funcoes import extrair_slices
import pywt
import matplotlib.pyplot as plt

caminho = "mini_ACDC/patient001/patient001_frame01.nii.gz"
fatias = extrair_slices(caminho)
fatia = fatias[4] 

coefs = pywt.swt2(fatia, 'haar', level=1)
cA, (cH, cV, cD) = coefs[0]

fig, axes = plt.subplots(2, 2, figsize=(10, 10))

axes[0, 0].imshow(cA, cmap="gray")
axes[0, 0].set_title("cA (Aproximação)")

axes[0, 1].imshow(cH, cmap="gray")
axes[0, 1].set_title("cH (Detalhe Horizontal)")

axes[1, 0].imshow(cV, cmap="gray")
axes[1, 0].set_title("cV (Detalhe Vertical)")

axes[1, 1].imshow(cD, cmap="gray")
axes[1, 1].set_title("cD (Detalhe Diagonal)")

for ax in axes.flatten():
    ax.axis("off")

plt.suptitle("Decomposição Wavelet 2D (Haar) - Fatia Central", fontsize=14)
plt.tight_layout()
plt.show()