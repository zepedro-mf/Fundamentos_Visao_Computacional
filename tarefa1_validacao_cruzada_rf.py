import numpy as np
from sklearn.ensemble import RandomForestClassifier

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
    calcular_dice_score,
    detetar_circulo_hough_volume,
    aplicar_bounding_box_hough,
    calcular_precision_recall,
    pos_processar_morfologia,
)

# ==========================================
# 0. CONFIGURAÇÃO
# ==========================================
SIGMA_FIXO        = 2.0
NUM_NIVEIS        = 3
WAVELET           = None
FATOR_LARGURA_BOX = 2.5
FATOR_ALTURA_BOX  = 2.5

# Parâmetros da limpeza morfológica
MIN_PIXEIS_MORF   = 20
USAR_ABERTURA     = False
RAIO_ABERTURA     = 1

OPCOES = [
    {"nome": "1. Apenas Prior Gaussiano",    "usar_prior": True,  "usar_box": False},
    {"nome": "2. Apenas Bounding Box Hough", "usar_prior": False, "usar_box": True},
    {"nome": "3. Prior Gaussiano + Box",     "usar_prior": True,  "usar_box": True},
]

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

volumes = []
for p in pacientes_info:
    mri_norm = normalizar_volume(load(p["mri"]))
    gt = load(p["gt"])
    cx, cy, raio = detetar_circulo_hough_volume(mri_norm)
    volumes.append({
        "id": p["id"],
        "mri": mri_norm,
        "gt": gt,
        "shape": mri_norm.shape,
        "hough": (cx, cy, raio),
    })


def avaliar_variante(usar_morfologia):
    resumo_geral = []

    for op in OPCOES:
        print("\n" + "=" * 65)
        print(f"A AVALIAR: {op['nome']} | Morfologia={usar_morfologia}")
        print("=" * 65)

        dados_op = []
        for v in volumes:
            X, y = extrair_caracteristicas_volume(
                v["mri"],
                v["gt"],
                sigma_fixo=SIGMA_FIXO,
                num_niveis=NUM_NIVEIS,
                wavelet=WAVELET,
                usar_canny_hough=op["usar_prior"],
            )
            dados_op.append({**v, "X": X, "y": y})

        dices_folds = []
        prec_folds = []
        rec_folds = []

        for fold_idx in range(len(dados_op)):
            teste = dados_op[fold_idx]
            treino = [dados_op[i] for i in range(len(dados_op)) if i != fold_idx]

            X_treino = np.vstack([d["X"] for d in treino])
            y_treino = np.concatenate([d["y"] for d in treino])
            X_treino_bal, y_treino_bal = balancear_dados_treino(
                X_treino, y_treino, proporcao_fundo=2.0
            )

            rf = RandomForestClassifier(
                n_estimators=100, max_depth=15, n_jobs=-1, random_state=42
            )
            rf.fit(X_treino_bal, y_treino_bal)

            y_pred = rf.predict(teste["X"])
            H, W, num_fatias = teste["shape"]
            vol_pred = np.moveaxis(y_pred.reshape((num_fatias, H, W)), 0, -1)

            if op["usar_box"]:
                cx, cy, raio = teste["hough"]
                vol_pred = aplicar_bounding_box_hough(
                    vol_pred,
                    cx,
                    cy,
                    raio,
                    fator_largura=FATOR_LARGURA_BOX,
                    fator_altura=FATOR_ALTURA_BOX,
                )

            if usar_morfologia:
                vol_pred = pos_processar_morfologia(
                    vol_pred,
                    min_pixeis=MIN_PIXEIS_MORF,
                    usar_abertura=USAR_ABERTURA,
                    raio_abertura=RAIO_ABERTURA,
                )

            y_pred_eval = np.moveaxis(vol_pred, -1, 0).ravel()

            dices = calcular_dice_score(teste["y"], y_pred_eval)
            pr = calcular_precision_recall(teste["y"], y_pred_eval)

            dices_folds.append(dices)
            prec_folds.append({k: pr[k]["Precision"] for k in ["RV", "MYO", "LV", "Media"]})
            rec_folds.append({k: pr[k]["Recall"] for k in ["RV", "MYO", "LV", "Media"]})

            print(
                f"Fold {fold_idx + 1} ({teste['id']}): "
                f"DSC Médio={dices['Media']*100:.1f}% "
                f"(RV={dices['RV']*100:.1f}%, MYO={dices['MYO']*100:.1f}%, LV={dices['LV']*100:.1f}%) | "
                f"Rec RV={pr['RV']['Recall']*100:.1f}% | Prec RV={pr['RV']['Precision']*100:.1f}%"
            )

        linha_resumo = {"Opcao": op["nome"]}
        for reg in ["RV", "MYO", "LV", "Media"]:
            d_vals = [d[reg] * 100 for d in dices_folds]
            p_vals = [p[reg] * 100 for p in prec_folds]
            r_vals = [r[reg] * 100 for r in rec_folds]
            linha_resumo[f"DSC_{reg}"] = f"{np.mean(d_vals):.2f}±{np.std(d_vals):.2f}"
            linha_resumo[f"Rec_{reg}"] = f"{np.mean(r_vals):.2f}%"
            linha_resumo[f"Prec_{reg}"] = f"{np.mean(p_vals):.2f}%"

        resumo_geral.append(linha_resumo)

    return resumo_geral


resumo_sem_morf = avaliar_variante(usar_morfologia=False)
resumo_com_morf = avaliar_variante(usar_morfologia=True)

for titulo, tabela in [
    ("SEM MORFOLOGIA", resumo_sem_morf),
    (f"COM MORFOLOGIA (min_pixeis={MIN_PIXEIS_MORF}, abertura={USAR_ABERTURA})", resumo_com_morf),
]:
    print("\n" + "=" * 95)
    print(f"RESUMO COMPARATIVO - {titulo}")
    print("=" * 95)
    for r in tabela:
        print(
            f"{r['Opcao']:28s} | "
            f"DSC Média: {r['DSC_Media']:12s} | "
            f"DSC RV: {r['DSC_RV']:12s} (Rec RV: {r['Rec_RV']:6s}, Prec RV: {r['Prec_RV']:6s}) | "
            f"DSC MYO: {r['DSC_MYO']:12s} | DSC LV: {r['DSC_LV']:12s}"
        )