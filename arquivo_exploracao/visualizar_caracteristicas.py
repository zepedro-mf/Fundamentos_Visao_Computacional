import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_completas,
    gerar_nomes_caracteristicas,
    visualizar_todas_caracteristicas,
    detetar_circulo_hough_volume,
    gerar_mapa_prior_hough,
    gerar_mapa_distancia_radial_hough,
)

# ==========================================
# 0. CONFIGURAÇÃO DAS CARACTERÍSTICAS
# (Altera aqui para True/False o que quiseres visualizar)
# ==========================================
SIGMA_FIXO       = 2.0
NUM_NIVEIS       = 3
WAVELET          = None
USAR_CANNY_HOUGH = True
USAR_DIST_RADIAL = True
USAR_LOCAL_STD   = True
USAR_DOG         = True
USAR_HESSIANA    = True

PACIENTE_CAMINHO = "mini_ACDC/patient001/patient001_frame01.nii.gz"
FATIA_IDX        = 4

# 1. Carregar e normalizar o volume (para o Hough usar todas as fatias)
mri_norm = normalizar_volume(load(PACIENTE_CAMINHO))
fatia = mri_norm[:, :, FATIA_IDX]
H, W = fatia.shape

# 2. Calcular mapas de Hough (se alguma opção de Hough estiver True)
prior_hough = None
dist_radial_hough = None
if USAR_CANNY_HOUGH or USAR_DIST_RADIAL:
    cx, cy, raio = detetar_circulo_hough_volume(mri_norm)
    if USAR_CANNY_HOUGH:
        prior_hough = gerar_mapa_prior_hough((H, W), cx, cy, raio)
    if USAR_DIST_RADIAL:
        dist_radial_hough = gerar_mapa_distancia_radial_hough((H, W), cx, cy, raio)

# 3. Extrair apenas as características marcadas como True
X = extrair_caracteristicas_completas(
    fatia,
    sigma_fixo=SIGMA_FIXO,
    num_niveis=NUM_NIVEIS,
    wavelet=WAVELET,
    prior_hough=prior_hough,
    dist_radial_hough=dist_radial_hough,
    usar_local_std=USAR_LOCAL_STD,
    usar_dog=USAR_DOG,
    usar_hessiana=USAR_HESSIANA,
)
print(f"Número de características extraídas: {X.shape[1]}")

nomes = gerar_nomes_caracteristicas(
    num_niveis=NUM_NIVEIS,
    wavelet=WAVELET,
    usar_canny_hough=USAR_CANNY_HOUGH,
    usar_dist_radial=USAR_DIST_RADIAL,
    usar_local_std=USAR_LOCAL_STD,
    usar_dog=USAR_DOG,
    usar_hessiana=USAR_HESSIANA,
)
visualizar_todas_caracteristicas(X, fatia.shape, nomes=nomes, n_cols=4)
