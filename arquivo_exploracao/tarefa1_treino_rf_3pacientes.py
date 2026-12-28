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
    calcular_dice_score
)

# ==========================================
# 0. CONFIGURAÇÃO DOS HIPERPARÂMETROS
# (Pode alterar aqui diretamente sem mexer nas funções!)
# ==========================================
SIGMA_FIXO       = 2.0   # Desvio padrão do filtro Gaussiano base
NUM_NIVEIS       = 3     # Número de níveis da pirâmide em cascata
WAVELET          = None  # None para FVC, ou 'haar'/'db4'
USAR_CANNY_HOUGH = True  # Adiciona o prior geométrico Canny + Hough Circular

cmap_coracao = ListedColormap(["blue", "green", "red"])

print("--- 1. Carregar Dados dos Pacientes ---")
# Treino: Patient 001 e Patient 004
mri_p1 = normalizar_volume(load("mini_ACDC/patient001/patient001_frame01.nii.gz"))
gt_p1  = load("mini_ACDC/patient001/patient001_frame01_gt.nii.gz")

mri_p4 = normalizar_volume(load("mini_ACDC/patient004/patient004_frame01.nii.gz"))
gt_p4  = load("mini_ACDC/patient004/patient004_frame01_gt.nii.gz")

# Teste: Patient 005 (nunca visto pelo modelo)
mri_p5 = normalizar_volume(load("mini_ACDC/patient005/patient005_frame01.nii.gz"))
gt_p5  = load("mini_ACDC/patient005/patient005_frame01_gt.nii.gz")

print(f"--- 2. Extrair Características dos Volumes (sigma={SIGMA_FIXO}, niveis={NUM_NIVEIS}, hough={USAR_CANNY_HOUGH}) ---")
X_p1, y_p1 = extrair_caracteristicas_volume(mri_p1, gt_p1, sigma_fixo=SIGMA_FIXO, num_niveis=NUM_NIVEIS, wavelet=WAVELET, usar_canny_hough=USAR_CANNY_HOUGH)
X_p4, y_p4 = extrair_caracteristicas_volume(mri_p4, gt_p4, sigma_fixo=SIGMA_FIXO, num_niveis=NUM_NIVEIS, wavelet=WAVELET, usar_canny_hough=USAR_CANNY_HOUGH)
X_test, y_test = extrair_caracteristicas_volume(mri_p5, gt_p5, sigma_fixo=SIGMA_FIXO, num_niveis=NUM_NIVEIS, wavelet=WAVELET, usar_canny_hough=USAR_CANNY_HOUGH)

# Juntar os volumes de treino
X_train = np.vstack([X_p1, X_p4])
y_train = np.concatenate([y_p1, y_p4])

print(f"Total de píxeis originais no treino: {X_train.shape[0]}")

print("--- 3. Balancear Amostras de Treino ---")
X_train_bal, y_train_bal = balancear_dados_treino(X_train, y_train, proporcao_fundo=2.0)
print(f"Total de píxeis após balanceamento: {X_train_bal.shape[0]}")

print("--- 4. Treinar Random Forest ---")
rf = RandomForestClassifier(
    n_estimators=100, 
    max_depth=15, 
    n_jobs=-1, 
    random_state=42
)
rf.fit(X_train_bal, y_train_bal)
print("Treino concluído com sucesso!")

print("--- 5. Prever no Paciente de Teste (Patient 005) ---")
y_pred = rf.predict(X_test)

# Calcular métrica de Dice no volume 3D completo do paciente de teste
dices = calcular_dice_score(y_test, y_pred)
print("\n=== RESULTADOS DICE (DSC) NO PATIENT 005 ===")
for regiao, score in dices.items():
    print(f"Dice {regiao:6s}: {score * 100:.2f}%")

# Reconstruir o volume 3D previsto com a forma original do Patient 005
H, W, num_fatias = mri_p5.shape
vol_pred = y_pred.reshape((num_fatias, H, W))
vol_pred = np.moveaxis(vol_pred, 0, -1)

# --- 6. Visualizar com Sobreposição e Transparência na Imagem Original ---
fatia_idx = 5  # Fatia central

fatia_img  = mri_p5[:, :, fatia_idx]
fatia_gt   = gt_p5[:, :, fatia_idx]
fatia_pred = vol_pred[:, :, fatia_idx]

# Mascarar o Fundo (classe 0) para ficar 100% transparente
gt_mascarado   = np.ma.masked_where(fatia_gt == 0, fatia_gt)
pred_mascarada = np.ma.masked_where(fatia_pred == 0, fatia_pred)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Imagem de Ressonância Original
axes[0].imshow(fatia_img, cmap="gray")
axes[0].set_title(f"Patient 005 - Original (Fatia {fatia_idx})")
axes[0].axis("off")

# Sobreposição do Ground Truth do Médico
axes[1].imshow(fatia_img, cmap="gray")
axes[1].imshow(gt_mascarado, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
axes[1].set_title("Referência do Médico (GT)")
axes[1].axis("off")

# Sobreposição da Previsão do Random Forest
axes[2].imshow(fatia_img, cmap="gray")
axes[2].imshow(pred_mascarada, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
axes[2].set_title(f"Previsão Random Forest\nDice Médio: {dices['Media']*100:.1f}%")
axes[2].axis("off")

plt.suptitle("Avaliação no Patient 005 (Azul: RV | Verde: MYO | Vermelho: LV)", fontsize=13)
plt.tight_layout()
plt.show()