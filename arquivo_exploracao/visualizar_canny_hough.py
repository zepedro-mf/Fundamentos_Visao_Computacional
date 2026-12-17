import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import ListedColormap

from file_io import load
from funcoes import (
    normalizar_volume,
    detetar_bordas_canny,
    detetar_circulo_hough_volume,
    gerar_mapa_prior_hough
)

# ==========================================
# CONFIGURAÇÃO CANNY + HOUGH CIRCULAR
# ==========================================
RAIO_MIN      = 20
RAIO_MAX      = 46
PASSO_RAIO    = 2
SIGMA_BLUR    = 1.5
CANNY_LOW     = 30
CANNY_HIGH    = 90
FATOR_LARGURA = 2.0  # Largura do mapa Gaussiano em múltiplos do raio detetado

pacientes = [
    ("Patient 001", "mini_ACDC/patient001/patient001_frame01.nii.gz", "mini_ACDC/patient001/patient001_frame01_gt.nii.gz"),
    ("Patient 004", "mini_ACDC/patient004/patient004_frame01.nii.gz", "mini_ACDC/patient004/patient004_frame01_gt.nii.gz"),
    ("Patient 005", "mini_ACDC/patient005/patient005_frame01.nii.gz", "mini_ACDC/patient005/patient005_frame01_gt.nii.gz"),
]

cmap_coracao = ListedColormap(["blue", "green", "red"])

fig, axes = plt.subplots(len(pacientes), 4, figsize=(18, 4.5 * len(pacientes)))

for i, (nome, cam_mri, cam_gt) in enumerate(pacientes):
    mri_norm = normalizar_volume(load(cam_mri))
    gt = load(cam_gt)

    # 1. Detetar o círculo dominante acumulando Canny + Hough ao longo do volume
    cx, cy, raio = detetar_circulo_hough_volume(
        mri_norm,
        raio_min=RAIO_MIN,
        raio_max=RAIO_MAX,
        passo_raio=PASSO_RAIO,
        sigma_blur=SIGMA_BLUR,
        canny_low=CANNY_LOW,
        canny_high=CANNY_HIGH
    )
    print(f"{nome} -> Círculo Hough detetado: centro=({cx}, {cy}), raio={raio} px")

    # 2. Selecionar a fatia central para visualização
    fatia_idx = mri_norm.shape[2] // 2
    fatia = mri_norm[:, :, fatia_idx]
    fatia_gt = gt[:, :, fatia_idx]

    bordas_canny = detetar_bordas_canny(fatia, sigma_blur=SIGMA_BLUR, canny_low=CANNY_LOW, canny_high=CANNY_HIGH)
    mapa_prior = gerar_mapa_prior_hough(fatia.shape, cx, cy, raio, fator_largura=FATOR_LARGURA)
    fatia_ponderada = fatia * (mapa_prior / 255.0)

    # Coluna 0: Original + GT + Círculo de Hough
    axes[i, 0].imshow(fatia, cmap="gray")
    gt_mask = np.ma.masked_where(fatia_gt == 0, fatia_gt)
    axes[i, 0].imshow(gt_mask, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.35, interpolation="nearest")
    axes[i, 0].add_patch(Circle((cx, cy), raio, color="yellow", fill=False, linewidth=2))
    axes[i, 0].plot(cx, cy, "y+", markersize=10, markeredgewidth=2)
    axes[i, 0].set_title(f"{nome} (Fatia {fatia_idx}) + Hough (r={raio})")
    axes[i, 0].axis("off")

    # Coluna 1: Bordas de Canny
    axes[i, 1].imshow(bordas_canny, cmap="gray")
    axes[i, 1].set_title("Bordas de Canny")
    axes[i, 1].axis("off")

    # Coluna 2: Nova Característica (Mapa Prior Geométrico)
    axes[i, 2].imshow(mapa_prior, cmap="hot", vmin=0, vmax=255)
    axes[i, 2].set_title(f"Feature: Prior Hough (fator={FATOR_LARGURA})")
    axes[i, 2].axis("off")

    # Coluna 3: Efeito visual (MRI ponderado pelo Prior)
    axes[i, 3].imshow(fatia_ponderada, cmap="gray")
    axes[i, 3].set_title("MRI Ponderada pelo Prior")
    axes[i, 3].axis("off")

plt.suptitle("Nova Característica: Junção Canny + Transformada de Hough Circular", fontsize=15, y=0.98)
fig.subplots_adjust(top=0.91, bottom=0.03, left=0.03, right=0.97, hspace=0.25, wspace=0.1)
plt.show()
