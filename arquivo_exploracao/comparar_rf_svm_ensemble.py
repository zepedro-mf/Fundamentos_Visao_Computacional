import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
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
MAX_AMOSTRAS_SVM = 25000  # Limite opcional para acelerar testes rápidos; usar None para usar tudo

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
    dados_pacientes.append({"id": p["id"], "X": X, "y": y})

modelos = ["RF", "SVM", "Ens_Prob", "Ens_Voto"]
historico_dsc = {m: [] for m in modelos}
historico_prec = {m: [] for m in modelos}
historico_rec = {m: [] for m in modelos}

for fold_idx, teste in enumerate(dados_pacientes):
    treino = [d for i, d in enumerate(dados_pacientes) if i != fold_idx]
    X_treino = np.vstack([d["X"] for d in treino])
    y_treino = np.concatenate([d["y"] for d in treino])

    X_bal, y_bal = balancear_dados_treino(
        X_treino, y_treino, proporcao_fundo=PROPORCAO_FUNDO, random_state=42
    )

    if MAX_AMOSTRAS_SVM is not None and len(y_bal) > MAX_AMOSTRAS_SVM:
        rng = np.random.default_rng(42)
        idx_sub = rng.choice(len(y_bal), size=MAX_AMOSTRAS_SVM, replace=False)
        X_bal_svm, y_bal_svm = X_bal[idx_sub], y_bal[idx_sub]
    else:
        X_bal_svm, y_bal_svm = X_bal, y_bal

    scaler = StandardScaler()
    X_bal_svm_sc = scaler.fit_transform(X_bal_svm)
    X_test_sc = scaler.transform(teste["X"])

    rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    rf.fit(X_bal, y_bal)

    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    svm.fit(X_bal_svm_sc, y_bal_svm)

    pred_rf = rf.predict(teste["X"])
    pred_svm = svm.predict(X_test_sc)

    prob_rf = rf.predict_proba(teste["X"])
    prob_svm = svm.predict_proba(X_test_sc)

    # Alinhar colunas de probabilidades caso alguma classe falte num subconjunto
    classes_rf = list(rf.classes_)
    classes_svm = list(svm.classes_)
    todas_classes = sorted(set(classes_rf) | set(classes_svm))

    prob_rf_full = np.zeros((len(teste["y"]), len(todas_classes)), dtype=np.float64)
    prob_svm_full = np.zeros((len(teste["y"]), len(todas_classes)), dtype=np.float64)
    for idx_c, c in enumerate(todas_classes):
        if c in classes_rf:
            prob_rf_full[:, idx_c] = prob_rf[:, classes_rf.index(c)]
        if c in classes_svm:
            prob_svm_full[:, idx_c] = prob_svm[:, classes_svm.index(c)]

    prob_media = 0.5 * (prob_rf_full + prob_svm_full)
    pred_ens_prob = np.array([todas_classes[i] for i in np.argmax(prob_media, axis=1)])

    # Votação simples entre 2 modelos: em empate, escolhe a classe com maior probabilidade média
    pred_ens_voto = np.where(pred_rf == pred_svm, pred_rf, pred_ens_prob)

    preds = {
        "RF": pred_rf,
        "SVM": pred_svm,
        "Ens_Prob": pred_ens_prob,
        "Ens_Voto": pred_ens_voto,
    }

    print(f"\n--- Fold {fold_idx + 1}: Teste em {teste['id']} ---")
    for nome, yp in preds.items():
        d = calcular_dice_score(teste["y"], yp)
        pr = calcular_precision_recall(teste["y"], yp)
        historico_dsc[nome].append(d["Media"] * 100)
        historico_prec[nome].append(pr["Media"]["Precision"] * 100)
        historico_rec[nome].append(pr["Media"]["Recall"] * 100)
        print(
            f"  {nome:9s} | DSC Med={d['Media']*100:5.1f}% "
            f"(RV={d['RV']*100:4.1f}%, MYO={d['MYO']*100:4.1f}%, LV={d['LV']*100:4.1f}%) | "
            f"Prec={pr['Media']['Precision']*100:5.1f}%, Rec={pr['Media']['Recall']*100:5.1f}%"
        )

print("\n" + "=" * 75)
print("RESUMO VALIDAÇÃO CRUZADA (Média ± DP em %)")
print("=" * 75)
for nome in modelos:
    d_arr = np.array(historico_dsc[nome])
    p_arr = np.array(historico_prec[nome])
    r_arr = np.array(historico_rec[nome])
    print(
        f"{nome:9s} | DSC Médio: {d_arr.mean():5.2f}±{d_arr.std():4.2f}% | "
        f"Prec Média: {p_arr.mean():5.2f}% | Rec Média: {r_arr.mean():5.2f}%"
    )