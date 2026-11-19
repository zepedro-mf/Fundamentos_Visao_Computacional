import numpy as np
from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_completas,
    gerar_nomes_caracteristicas,
    visualizar_todas_caracteristicas
)

# 1. Carregar uma fatia central
mri = load("mini_ACDC/patient001/patient001_frame01.nii.gz")
fatia = normalizar_volume(mri)[:, :, 4]

# ==========================================
# CONFIGURAÇÃO DOS HIPERPARÂMETROS
# (Pode alterar aqui sem ter de mexer nas funções!)
# ==========================================
SIGMA_FIXO = 2.0   # Desvio padrão do filtro Gaussiano base
NUM_NIVEIS = 5   # Número de níveis da pirâmide em cascata
WAVELET    = None  # None para 10-16 features puras de FVC, ou 'haar'/'db4' 

X = extrair_caracteristicas_completas(fatia, SIGMA_FIXO, NUM_NIVEIS, WAVELET)
print(f"Número de características extraídas: {X.shape[1]}")

nomes = gerar_nomes_caracteristicas(num_niveis=NUM_NIVEIS, wavelet=WAVELET)
visualizar_todas_caracteristicas(X, fatia.shape, nomes=nomes, n_cols=4)