import os, sys
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)  # os caminhos dos dados são relativos à raiz do projeto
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
    extrair_indices_fronteira,
    balancear_com_realimentacao
)

# ==========================================
# 0. CONFIGURAÇÃO DOS HIPERPARÂMETROS
# ==========================================
SIGMA_FIXO = 2.0   
NUM_NIVEIS = 5     
WAVELET    = None 

cmap_coracao = ListedColormap(["blue", "green", "red"])

print("--- 1. Carregar Dados dos Pacientes ---")
# Treino: Patient 001 e Patient 004
mri_p1 = normalizar_volume(load("mini_ACDC/patient001/patient001_frame01.nii.gz"))
gt_p1  = load("mini_ACDC/patient001/patient001_frame01_gt.nii.gz")

mri_p4 = normalizar_volume(load("mini_ACDC/patient004/patient004_frame01.nii.gz"))
gt_p4  = load("mini_ACDC/patient004/patient004_frame01_gt.nii.gz")

# Teste: Patient 005
mri_p5 = normalizar_volume(load("mini_ACDC/patient005/patient005_frame01.nii.gz"))
gt_p5  = load("mini_ACDC/patient005/patient005_frame01_gt.nii.gz")

print(f"--- 2. Extrair Características dos Volumes (sigma={SIGMA_FIXO}, niveis={NUM_NIVEIS}) ---")
X_p1, y_p1 = extrair_caracteristicas_volume(mri_p1, gt_p1, sigma_fixo=SIGMA_FIXO, num_niveis=NUM_NIVEIS, wavelet=WAVELET)
X_p4, y_p4 = extrair_caracteristicas_volume(mri_p4, gt_p4, sigma_fixo=SIGMA_FIXO, num_niveis=NUM_NIVEIS, wavelet=WAVELET)
X_test, y_test = extrair_caracteristicas_volume(mri_p5, gt_p5, sigma_fixo=SIGMA_FIXO, num_niveis=NUM_NIVEIS, wavelet=WAVELET)

# Juntar os dados de treino completos
X_treino_total = np.vstack([X_p1, X_p4])
y_treino_total = np.concatenate([y_p1, y_p4])

# =========================================================================
# VISUALIZAÇÃO DAS FRONTEIRAS DETETADAS (O que pediu para ver!)
# =========================================================================
print("\n--- Visualizar as Fronteiras Anatómicas Detetadas por Morfologia ---")
fatia_demo_idx = 5
fatia_gt_demo = gt_p1[:, :, fatia_demo_idx]

# Detetar fronteiras no volume do Patient 001
indices_front_p1 = extrair_indices_fronteira(gt_p1)

# Reconstruir a máscara booleana 3D das fronteiras
mascara_front_3d = np.zeros_like(gt_p1, dtype=bool)
mascara_front_3d.ravel()[indices_front_p1] = True
fatia_front_demo = mascara_front_3d[:, :, fatia_demo_idx]

fig, ax_f = plt.subplots(1, 3, figsize=(15, 5))
ax_f[0].imshow(mri_p1[:, :, fatia_demo_idx], cmap="gray")
ax_f[0].set_title("Patient 001 - Fatia Original")
ax_f[0].axis("off")

# Painel 2: Sobreposição do Ground Truth transparente sobre a imagem original
ax_f[1].imshow(mri_p1[:, :, fatia_demo_idx], cmap="gray")
gt_demo_mascarado = np.ma.masked_where(fatia_gt_demo == 0, fatia_gt_demo)
ax_f[1].imshow(gt_demo_mascarado, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
ax_f[1].set_title("Ground Truth (Regiões)")
ax_f[1].axis("off")

# Sobrepor as linhas de fronteira a amarelo sobre a imagem original
ax_f[2].imshow(mri_p1[:, :, fatia_demo_idx], cmap="gray")
front_mascarada = np.ma.masked_where(~fatia_front_demo, fatia_front_demo)
ax_f[2].imshow(front_mascarada, cmap="spring", alpha=0.85, interpolation="nearest")
ax_f[2].set_title("Fronteiras Anatómicas Extraídas (Rosa/Amarelo)")
ax_f[2].axis("off")

plt.suptitle("Mapeamento Morfológico de Fronteiras entre Estruturas", fontsize=14)
plt.tight_layout()
plt.show()

# =========================================================================
# FASE 1: TREINO DO MODELO BASE (Sem Realimentação)
# =========================================================================
print("\n--- 3. Treinar Random Forest Base (Fase 1) ---")
X_tr_base, y_tr_base = balancear_dados_treino(X_treino_total, y_treino_total, proporcao_fundo=2.0)
rf_base = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
rf_base.fit(X_tr_base, y_tr_base)

y_pred_base = rf_base.predict(X_test)
dice_base = calcular_dice_score(y_test, y_pred_base)
print(f"Dice Base (Patient 005): RV={dice_base['RV']*100:.1f}%, MYO={dice_base['MYO']*100:.1f}%, LV={dice_base['LV']*100:.1f}% | Média={dice_base['Media']*100:.1f}%")

# =========================================================================
# FASE 2: REALIMENTAÇÃO DE ERROS E FRONTEIRAS (TAREFA II)
# =========================================================================
print("\n--- 4. Minerar Amostras Difíceis: Fronteiras + Falsos Positivos ---")
# 1. Extrair os índices de fronteira de ambos os pacientes de treino
# Atenção ao desfasamento do Patient 004 no array empilhado:
indices_front_p4 = extrair_indices_fronteira(gt_p4) + len(y_p1)
indices_fronteira_total = np.concatenate([indices_front_p1, indices_front_p4])

# 2. Testar Hipótese A: Apenas Amostras de Fronteira (max_fracao_erros = 0.0)
X_reforcado, y_reforcado, n_erros, n_front = balancear_com_realimentacao(
    X_treino_total, 
    y_treino_total, 
    rf_base, 
    indices_fronteira_total, 
    proporcao_fundo=2.0,
    max_fracao_erros=0.1  # ZERO falsos positivos: apenas reforço de fronteira!
)

print(f"Amostras de fronteira adicionadas: {n_front}")
print(f"Amostras mal classificadas (Falsos Positivos) adicionadas: {n_erros}")
print(f"Total de amostras no conjunto enriquecido: {len(y_reforcado)}")

print("\n--- 5. Retreinar Random Forest com Realimentação de Erros (Fase 2) ---")
rf_reforcado = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
rf_reforcado.fit(X_reforcado, y_reforcado)

y_pred_reforcado = rf_reforcado.predict(X_test)
dice_reforcado = calcular_dice_score(y_test, y_pred_reforcado)
print(f"Dice Reforçado (Patient 005): RV={dice_reforcado['RV']*100:.1f}%, MYO={dice_reforcado['MYO']*100:.1f}%, LV={dice_reforcado['LV']*100:.1f}% | Média={dice_reforcado['Media']*100:.1f}%")

# =========================================================================
# COMPARAÇÃO VISUAL: ANTES vs. DEPOIS DA TAREFA II
# =========================================================================
H, W, num_fatias = mri_p5.shape

# Reconstruir volumes 3D
vol_base = np.moveaxis(y_pred_base.reshape((num_fatias, H, W)), 0, -1)
vol_reforcado = np.moveaxis(y_pred_reforcado.reshape((num_fatias, H, W)), 0, -1)

fatia_idx = 5
fatia_mri = mri_p5[:, :, fatia_idx]
fatia_gt  = gt_p5[:, :, fatia_idx]

gt_mask = np.ma.masked_where(fatia_gt == 0, fatia_gt)
base_mask = np.ma.masked_where(vol_base[:, :, fatia_idx] == 0, vol_base[:, :, fatia_idx])
reforcada_mask = np.ma.masked_where(vol_reforcado[:, :, fatia_idx] == 0, vol_reforcado[:, :, fatia_idx])

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

# 1. Original
axes[0].imshow(fatia_mri, cmap="gray")
axes[0].set_title(f"Patient 005 - Original (Fatia {fatia_idx})")
axes[0].axis("off")

# 2. Ground Truth
axes[1].imshow(fatia_mri, cmap="gray")
axes[1].imshow(gt_mask, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
axes[1].set_title("Ground Truth (Médico)")
axes[1].axis("off")

# 3. Previsão Base (Tarefa I)
axes[2].imshow(fatia_mri, cmap="gray")
axes[2].imshow(base_mask, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
axes[2].set_title(f"Tarefa I: RF Base\nDice Médio: {dice_base['Media']*100:.1f}%")
axes[2].axis("off")

# 4. Previsão Reforçada (Tarefa II)
axes[3].imshow(fatia_mri, cmap="gray")
axes[3].imshow(reforcada_mask, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
axes[3].set_title(f"Tarefa II: RF com Realimentação\nDice Médio: {dice_reforcado['Media']*100:.1f}%")
axes[3].axis("off")

plt.suptitle("Impacto da Tarefa II: Realimentação de Erros Anteriores e Fronteiras", fontsize=15)
plt.tight_layout()
plt.show()