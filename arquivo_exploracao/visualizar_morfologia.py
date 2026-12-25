import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.ensemble import RandomForestClassifier

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
    calcular_dice_score,
    pos_processar_morfologia,
)

# ==========================================
# CONFIGURAÇÃO
# ==========================================
SIGMA_FIXO       = 2.0
NUM_NIVEIS       = 3
WAVELET          = None
USAR_CANNY_HOUGH = True
USAR_DIST_RADIAL = True
USAR_LOCAL_STD   = True
USAR_DOG         = True
USAR_HESSIANA    = True

MIN_PIXEIS_MORF  = 20
RAIO_FECHO       = 2
RAIO_PROXIMIDADE = 4

pacientes_treino = [
    ("mini_ACDC/patient001/patient001_frame01.nii.gz", "mini_ACDC/patient001/patient001_frame01_gt.nii.gz"),
    ("mini_ACDC/patient004/patient004_frame01.nii.gz", "mini_ACDC/patient004/patient004_frame01_gt.nii.gz"),
]
teste_mri_path = "mini_ACDC/patient005/patient005_frame01.nii.gz"
teste_gt_path  = "mini_ACDC/patient005/patient005_frame01_gt.nii.gz"

kwargs_feat = dict(
    sigma_fixo=SIGMA_FIXO,
    num_niveis=NUM_NIVEIS,
    wavelet=WAVELET,
    usar_canny_hough=USAR_CANNY_HOUGH,
    usar_dist_radial=USAR_DIST_RADIAL,
    usar_local_std=USAR_LOCAL_STD,
    usar_dog=USAR_DOG,
    usar_hessiana=USAR_HESSIANA,
)

X_list, y_list = [], []
for m_p, g_p in pacientes_treino:
    X_i, y_i = extrair_caracteristicas_volume(normalizar_volume(load(m_p)), load(g_p), **kwargs_feat)
    X_list.append(X_i)
    y_list.append(y_i)

X_bal, y_bal = balancear_dados_treino(np.vstack(X_list), np.concatenate(y_list), proporcao_fundo=2.0)
rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
rf.fit(X_bal, y_bal)

mri_teste = normalizar_volume(load(teste_mri_path))
gt_teste  = load(teste_gt_path)
X_teste, y_teste = extrair_caracteristicas_volume(mri_teste, gt_teste, **kwargs_feat)

H, W, num_fatias = mri_teste.shape
y_pred = rf.predict(X_teste)
vol_bruto = np.moveaxis(y_pred.reshape((num_fatias, H, W)), 0, -1)

# Etapa 1 da morfologia: apenas Fecho + Fill Holes + Min Pixeis (sem filtro 3D)
vol_etapa1 = pos_processar_morfologia(
    vol_bruto,
    min_pixeis=MIN_PIXEIS_MORF,
    usar_fecho=True,
    raio_fecho=RAIO_FECHO,
    preencher_buracos=True,
    manter_maior_componente=False,
)

# Etapa 2 da morfologia: + Filtro 3D da Maior Componente (elimina ilhas distantes)
vol_final = pos_processar_morfologia(
    vol_bruto,
    min_pixeis=MIN_PIXEIS_MORF,
    usar_fecho=True,
    raio_fecho=RAIO_FECHO,
    preencher_buracos=True,
    manter_maior_componente=True,
    raio_proximidade=RAIO_PROXIMIDADE,
)

d_bruto  = calcular_dice_score(y_teste, np.moveaxis(vol_bruto, -1, 0).ravel())
d_etapa1 = calcular_dice_score(y_teste, np.moveaxis(vol_etapa1, -1, 0).ravel())
d_final  = calcular_dice_score(y_teste, np.moveaxis(vol_final, -1, 0).ravel())

cmap_coracao = ListedColormap(["blue", "green", "red"])
fatia_idx = num_fatias // 2
fatia_img = mri_teste[:, :, fatia_idx]

paineis = [
    ("1. RF Bruto (Antes)",             vol_bruto[:, :, fatia_idx],  d_bruto["Media"]),
    ("2. + Fecho & Fill Holes",         vol_etapa1[:, :, fatia_idx], d_etapa1["Media"]),
    ("3. + Maior Componente 3D (Final)",vol_final[:, :, fatia_idx],  d_final["Media"]),
    ("4. Referência do Médico (GT)",    gt_teste[:, :, fatia_idx],   None),
]

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, (titulo, mask, dsc) in zip(axes, paineis):
    ax.imshow(fatia_img, cmap="gray")
    m = np.ma.masked_where(mask == 0, mask)
    ax.imshow(m, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
    ax.set_title(f"{titulo}\nDSC Médio: {dsc*100:.1f}%" if dsc is not None else titulo)
    ax.axis("off")

plt.suptitle(f"Efeito Visual Passo a Passo da Morfologia Matemática - Patient 005 (Fatia {fatia_idx})", fontsize=14)
plt.tight_layout()
plt.show()
