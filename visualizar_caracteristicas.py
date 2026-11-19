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

num_niveis = 5
wavelet = None  

X = extrair_caracteristicas_completas(fatia, num_niveis=num_niveis, wavelet=wavelet)
print(f"Número de características extraídas: {X.shape[1]}")

nomes = gerar_nomes_caracteristicas(num_niveis=num_niveis, wavelet=wavelet)
visualizar_todas_caracteristicas(X, fatia.shape, nomes=nomes, n_cols=4)