import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
    extrair_indices_fronteira,
    balancear_com_realimentacao,
    calcular_dice_score,
    calcular_precision_recall,
)

# ==========================================
# 0. CONFIGURAÇÃO
# ==========================================
SIGMA_FIXO       = 2.0
NUM_NIVEIS       = 3
WAVELET          = None
USAR_CANNY_HOUGH = True

PROPORCAO_FUNDO   = 2.0
MAX_FRACAO_ERROS = 0.1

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

dados_pacientes = []
for p in pacientes_info:
    mri_norm = normalizar_volume(load(p["mri"]))
    gt = load(p["gt"])
    X, y = extrair_caracteristicas_volume(
        mri_norm,
        gt,
        sigma_fixo=SIGMA_FIXO,
        num_niveis=NUM_NIVEIS,
        wavelet=WAVELET,
        usar_canny_hough=USAR_CANNY_HOUGH,
    )
    dados_pacientes.append({
        "id": p["id"],
        "mri": mri_norm,
        "gt": gt,
        "X": X,
        "y": y,
    })


def avaliar_modo(usar_realimentacao):
    dices_folds, prec_folds, rec_folds = [], [], []

    for fold_idx in range(len(dados_pacientes)):
        teste = dados_pacientes[fold_idx]
        treino = [dados_pacientes[i] for i in range(len(dados_pacientes)) if i != fold_idx]

        X_treino = np.vstack([d["X"] for d in treino])
        y_treino = np.concatenate([d["y"] for d in treino])

        X_bal, y_bal = balancear_dados_treino(
            X_treino, y_treino, proporcao_fundo=PROPORCAO_FUNDO, random_state=42
        )
        rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
        rf.fit(X_bal, y_bal)

        if usar_realimentacao:
            indices_fronteira_lista = []
            offset = 0
            for d in treino:
                idx_f_pac = extrair_indices_fronteira(d["gt"]) + offset
                indices_fronteira_lista.append(idx_f_pac)
                offset += d["X"].shape[0]

            indices_fronteira = (
                np.concatenate(indices_fronteira_lista)
                if indices_fronteira_lista
                else np.array([], dtype=int)
            )

            X_ref, y_ref, n_erros, n_front = balancear_com_realimentacao(
                X_treino,
                y_treino,
                rf,
                indices_fronteira,
                proporcao_fundo=PROPORCAO_FUNDO,
                max_fracao_erros=MAX_FRACAO_ERROS,
                random_state=42,
            )
            rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
            rf.fit(X_ref, y_ref)
            print(
                f"  Fold {fold_idx + 1} ({teste['id']}): +{n_erros} falsos positivos, "
                f"+{n_front} fronteiras -> total treino={X_ref.shape[0]}"
            )

        y_pred = rf.predict(teste["X"])
        dices = calcular_dice_score(teste["y"], y_pred)
        pr = calcular_precision_recall(teste["y"], y_pred)

        dices_folds.append(dices)
        prec_folds.append({k: pr[k]["Precision"] for k in ["RV", "MYO", "LV", "Media"]})
        rec_folds.append({k: pr[k]["Recall"] for k in ["RV", "MYO", "LV", "Media"]})

        print(
            f"  Resultado {teste['id']}: DSC Médio={dices['Media']*100:.1f}% "
            f"(RV={dices['RV']*100:.1f}%, MYO={dices['MYO']*100:.1f}%, LV={dices['LV']*100:.1f}%) | "
            f"Prec Média={pr['Media']['Precision']*100:.1f}%, Rec Média={pr['Media']['Recall']*100:.1f}%"
        )

    resumo = {}
    for reg in ["RV", "MYO", "LV", "Media"]:
        d_vals = [d[reg] * 100 for d in dices_folds]
        p_vals = [p[reg] * 100 for p in prec_folds]
        r_vals = [r[reg] * 100 for r in rec_folds]
        resumo[reg] = {
            "dsc": f"{np.mean(d_vals):.2f}±{np.std(d_vals):.2f}",
            "prec": f"{np.mean(p_vals):.2f}%",
            "rec": f"{np.mean(r_vals):.2f}%",
        }
    return resumo


print("\n=== 1. SEM REALIMENTAÇÃO ===")
r_sem = avaliar_modo(False)

print("\n=== 2. COM REALIMENTAÇÃO DE ERROS E FRONTEIRAS ===")
r_com = avaliar_modo(True)

print("\n" + "=" * 85)
print("COMPARAÇÃO: SEM vs. COM REALIMENTAÇÃO")
print("=" * 85)
for nome, res in [("Sem Realimentação", r_sem), ("Com Realimentação", r_com)]:
    print(
        f"{nome:20s} | DSC Média: {res['Media']['dsc']:12s} | "
        f"RV: {res['RV']['dsc']:12s} | MYO: {res['MYO']['dsc']:12s} | "
        f"LV: {res['LV']['dsc']:12s} | Prec Med: {res['Media']['prec']:6s} | Rec Med: {res['Media']['rec']:6s}"
    )