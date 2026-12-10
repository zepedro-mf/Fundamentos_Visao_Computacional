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
# (Pode alterar aqui sem ter de mexer nas funções!)
# ==========================================
SIGMA_FIXO       = 2.0   # Desvio padrão do filtro Gaussiano base
NUM_NIVEIS       = 3     # Número de níveis da pirâmide em cascata
WAVELET          = None  # None para features puras de FVC, ou 'haar'/'db4'
USAR_CANNY_HOUGH = True  # Adiciona o prior geométrico Canny + Hough Circular

# 1. Configuração dos Pacientes
pacientes_info = [
    {
        "id": "Patient 001",
        "mri": "mini_ACDC/patient001/patient001_frame01.nii.gz",
        "gt":  "mini_ACDC/patient001/patient001_frame01_gt.nii.gz"
    },
    {
        "id": "Patient 004",
        "mri": "mini_ACDC/patient004/patient004_frame01.nii.gz",
        "gt":  "mini_ACDC/patient004/patient004_frame01_gt.nii.gz"
    },
    {
        "id": "Patient 005",
        "mri": "mini_ACDC/patient005/patient005_frame01.nii.gz",
        "gt":  "mini_ACDC/patient005/patient005_frame01_gt.nii.gz"
    }
]

# Mapa de cores anatómico com transparência:
# 1 = Azul (RV), 2 = Verde (MYO), 3 = Vermelho (LV)
cmap_coracao = ListedColormap(["blue", "green", "red"])

print("=== ETAPA 1: Carregar Dados dos Pacientes ===")
dados_pacientes = []

for p in pacientes_info:
    print(f"A processar {p['id']}...")
    mri_norm = normalizar_volume(load(p["mri"]))
    gt = load(p["gt"])
    
    # Extrair as características com os hiperparâmetros configurados
    X, y = extrair_caracteristicas_volume(
        mri_norm, 
        gt, 
        sigma_fixo=SIGMA_FIXO, 
        num_niveis=NUM_NIVEIS, 
        wavelet=WAVELET,
        usar_canny_hough=USAR_CANNY_HOUGH
    )
    
    dados_pacientes.append({
        "id": p["id"],
        "mri": mri_norm,
        "gt": gt,
        "X": X,
        "y": y,
        "shape": mri_norm.shape
    })

print("\n=== ETAPA 2: Validação Cruzada com Visualização de Sobreposição ===")
resultados_folds = []

for fold_idx in range(len(dados_pacientes)):
    teste = dados_pacientes[fold_idx]
    treino = [dados_pacientes[i] for i in range(len(dados_pacientes)) if i != fold_idx]
    nomes_treino = [d["id"] for d in treino]
    
    print(f"\n--- FOLD {fold_idx + 1}: Teste em {teste['id']} ---")
    
    # 1. Preparar Treino e Balancear
    X_treino = np.vstack([d["X"] for d in treino])
    y_treino = np.concatenate([d["y"] for d in treino])
    X_treino_bal, y_treino_bal = balancear_dados_treino(X_treino, y_treino, proporcao_fundo=2.0)
    
    # 2. Treinar Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    rf.fit(X_treino_bal, y_treino_bal)
    
    # 3. Prever no paciente de teste
    y_pred = rf.predict(teste["X"])
    
    # 4. Avaliar com Dice
    dices = calcular_dice_score(teste["y"], y_pred)
    resultados_folds.append(dices)
    print(f"Dice {teste['id']}: RV={dices['RV']*100:.1f}%, MYO={dices['MYO']*100:.1f}%, LV={dices['LV']*100:.1f}% | Média={dices['Media']*100:.1f}%")
    
    # 5. Reconstruir o volume 3D previsto
    H, W, num_fatias = teste["shape"]
    vol_pred = y_pred.reshape((num_fatias, H, W))
    vol_pred = np.moveaxis(vol_pred, 0, -1)
    
    # 6. Selecionar uma fatia central para visualização
    fatia_idx = num_fatias // 2
    fatia_img = teste["mri"][:, :, fatia_idx]
    fatia_gt  = teste["gt"][:, :, fatia_idx]
    fatia_pred = vol_pred[:, :, fatia_idx]
    
    # Mascarar o Fundo (classe 0) para ficar totalmente transparente
    gt_mascarado = np.ma.masked_where(fatia_gt == 0, fatia_gt)
    pred_mascarada = np.ma.masked_where(fatia_pred == 0, fatia_pred)
    
    # 7. Criar os 3 gráficos lado a lado
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Painel 1: Imagem Original
    axes[0].imshow(fatia_img, cmap="gray")
    axes[0].set_title(f"{teste['id']} - Fatia Original ({fatia_idx})")
    axes[0].axis("off")
    
    # Painel 2: Sobreposição do Ground Truth do Médico
    axes[1].imshow(fatia_img, cmap="gray")
    axes[1].imshow(gt_mascarado, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
    axes[1].set_title("Referência do Médico (GT)")
    axes[1].axis("off")
    
    # Painel 3: Sobreposição da Previsão do Random Forest
    axes[2].imshow(fatia_img, cmap="gray")
    axes[2].imshow(pred_mascarada, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
    axes[2].set_title(f"Previsão Random Forest\nDice Médio: {dices['Media']*100:.1f}%")
    axes[2].axis("off")
    
    plt.suptitle(f"Fold {fold_idx + 1} - Avaliação em {teste['id']} (Azul: RV | Verde: MYO | Vermelho: LV)", fontsize=13)
    plt.tight_layout()
    plt.show()

print("\n" + "=" * 55)
print(f"=== RESUMO VALIDAÇÃO CRUZADA (niveis={NUM_NIVEIS}, hough={USAR_CANNY_HOUGH}) ===")
print("=" * 55)
for regiao in ["RV", "MYO", "LV", "Media"]:
    scores = [res[regiao] * 100 for res in resultados_folds]
    print(f"Dice {regiao:6s}: {np.mean(scores):.2f}% ± {np.std(scores):.2f}%")