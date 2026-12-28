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
    calcular_precision_recall,
    pos_processar_morfologia,
)

# ==========================================
# 0. CONFIGURAÇÃO
# ==========================================
SIGMA_FIXO       = 2.0
NUM_NIVEIS       = 3
WAVELET          = None
USAR_CANNY_HOUGH = True
USAR_DIST_RADIAL = True
USAR_LOCAL_STD   = True
USAR_DOG         = True
USAR_HESSIANA    = True
USAR_MORFOLOGIA         = True
MIN_PIXEIS_MORF         = 20
USAR_ABERTURA           = False
RAIO_ABERTURA           = 1
USAR_FECHO              = True
RAIO_FECHO              = 2
PREENCHER_BURACOS       = True
MANTER_MAIOR_COMPONENTE = True
RAIO_PROXIMIDADE        = 4

pacientes_info = [
    {
        "id": "Patient 001",
        "mri": "mini_ACDC/patient001/patient001_frame01.nii.gz",
        "gt":  "mini_ACDC/patient001/patient001_frame01_gt.nii.gz",
    },
    {
        "id": "Patient 004",
        "mri": "mini_ACDC/patient004/patient004_frame01.nii.gz",
        "gt":  "mini_ACDC/patient004/patient004_frame01_gt.nii.gz",
    },
    {
        "id": "Patient 005",
        "mri": "mini_ACDC/patient005/patient005_frame01.nii.gz",
        "gt":  "mini_ACDC/patient005/patient005_frame01_gt.nii.gz",
    },
]

# Mapa de cores anatómico: 1 = Azul (RV), 2 = Verde (MYO), 3 = Vermelho (LV)
cmap_coracao = ListedColormap(["blue", "green", "red"])

print("=== ETAPA 1: Carregar Dados e Extrair Características ===")
dados_pacientes = []
for p in pacientes_info:
    print(f"A processar {p['id']}...")
    mri_norm = normalizar_volume(load(p["mri"]))
    gt = load(p["gt"])
    X, y = extrair_caracteristicas_volume(
        mri_norm,
        gt,
        sigma_fixo=SIGMA_FIXO,
        num_niveis=NUM_NIVEIS,
        wavelet=WAVELET,
        usar_canny_hough=USAR_CANNY_HOUGH,
        usar_dist_radial=USAR_DIST_RADIAL,
        usar_local_std=USAR_LOCAL_STD,
        usar_dog=USAR_DOG,
        usar_hessiana=USAR_HESSIANA,
    )
    dados_pacientes.append({
        "id": p["id"],
        "mri": mri_norm,
        "gt": gt,
        "X": X,
        "y": y,
        "shape": mri_norm.shape,
    })

print(f"Total de características por píxel: {dados_pacientes[0]['X'].shape[1]}")
print("\n=== ETAPA 2: Validação Cruzada (Leave-One-Patient-Out) ===")

dices_antes_folds = []
dices_folds = []
prec_folds = []
rec_folds = []

for fold_idx, teste in enumerate(dados_pacientes):
    treino = [d for i, d in enumerate(dados_pacientes) if i != fold_idx]

    X_treino = np.vstack([d["X"] for d in treino])
    y_treino = np.concatenate([d["y"] for d in treino])
    X_treino_bal, y_treino_bal = balancear_dados_treino(X_treino, y_treino, proporcao_fundo=2.0)

    rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    rf.fit(X_treino_bal, y_treino_bal)

    y_pred = rf.predict(teste["X"])
    H, W, num_fatias = teste["shape"]
    vol_pred_antes = np.moveaxis(y_pred.reshape((num_fatias, H, W)), 0, -1)
    dices_antes = calcular_dice_score(teste["y"], y_pred)
    dices_antes_folds.append(dices_antes)

    if USAR_MORFOLOGIA:
        vol_pred = pos_processar_morfologia(
            vol_pred_antes,
            min_pixeis=MIN_PIXEIS_MORF,
            usar_abertura=USAR_ABERTURA,
            raio_abertura=RAIO_ABERTURA,
            usar_fecho=USAR_FECHO,
            raio_fecho=RAIO_FECHO,
            preencher_buracos=PREENCHER_BURACOS,
            manter_maior_componente=MANTER_MAIOR_COMPONENTE,
            raio_proximidade=RAIO_PROXIMIDADE,
        )
    else:
        vol_pred = vol_pred_antes

    y_pred_eval = np.moveaxis(vol_pred, -1, 0).ravel()

    dices = calcular_dice_score(teste["y"], y_pred_eval)
    pr = calcular_precision_recall(teste["y"], y_pred_eval)

    dices_folds.append(dices)
    prec_folds.append({k: pr[k]["Precision"] for k in ["RV", "MYO", "LV", "Media"]})
    rec_folds.append({k: pr[k]["Recall"] for k in ["RV", "MYO", "LV", "Media"]})

    print(
        f"\n--- FOLD {fold_idx + 1}: Teste em {teste['id']} ---\n"
        f"Antes Morf : RV={dices_antes['RV']*100:.1f}%, MYO={dices_antes['MYO']*100:.1f}%, "
        f"LV={dices_antes['LV']*100:.1f}% | Média={dices_antes['Media']*100:.1f}%\n"
        f"Após Morf  : RV={dices['RV']*100:.1f}%, MYO={dices['MYO']*100:.1f}%, "
        f"LV={dices['LV']*100:.1f}% | Média={dices['Media']*100:.1f}%\n"
        f"Prec / Rec : Prec={pr['Media']['Precision']*100:.1f}% | Rec={pr['Media']['Recall']*100:.1f}%"
    )

    # Visualização com sobreposição transparente na fatia central (3 painéis)
    fatia_idx = num_fatias // 2
    fatia_img = teste["mri"][:, :, fatia_idx]
    fatia_gt = teste["gt"][:, :, fatia_idx]
    fatia_pred = vol_pred[:, :, fatia_idx]

    gt_mascarado = np.ma.masked_where(fatia_gt == 0, fatia_gt)
    pred_mascarada = np.ma.masked_where(fatia_pred == 0, fatia_pred)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].imshow(fatia_img, cmap="gray")
    axes[0].set_title(f"{teste['id']} - Fatia Original ({fatia_idx})")
    axes[0].axis("off")

    axes[1].imshow(fatia_img, cmap="gray")
    axes[1].imshow(gt_mascarado, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
    axes[1].set_title("Referência do Médico (GT)")
    axes[1].axis("off")

    axes[2].imshow(fatia_img, cmap="gray")
    axes[2].imshow(pred_mascarada, cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
    axes[2].set_title(f"Previsão Random Forest\nDSC Médio: {dices['Media']*100:.1f}%")
    axes[2].axis("off")

    plt.suptitle(
        f"Fold {fold_idx + 1} - {teste['id']} (Azul: RV | Verde: MYO | Vermelho: LV)",
        fontsize=13,
    )
    plt.tight_layout()
    plt.show()

print("\n" + "=" * 75)
print("=== RESUMO FINAL VALIDAÇÃO CRUZADA (Média ± Desvio Padrão) ===")
print("=" * 75)
for reg in ["RV", "MYO", "LV", "Media"]:
    da_vals = [d[reg] * 100 for d in dices_antes_folds]
    d_vals = [d[reg] * 100 for d in dices_folds]
    p_vals = [p[reg] * 100 for p in prec_folds]
    r_vals = [r[reg] * 100 for r in rec_folds]
    print(
        f"{reg:6s} | DSC Antes: {np.mean(da_vals):5.2f}% | "
        f"DSC Após Morf: {np.mean(d_vals):5.2f}±{np.std(d_vals):4.2f}% | "
        f"Prec: {np.mean(p_vals):5.2f}% | Rec: {np.mean(r_vals):5.2f}%"
    )
