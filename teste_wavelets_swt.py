import numpy as np
from sklearn.ensemble import RandomForestClassifier

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
)
from funcoes_liem import calcular_metricas_completas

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

volumes = [
    {
        "id": p["id"],
        "mri": normalizar_volume(load(p["mri"])),
        "gt": load(p["gt"]),
    }
    for p in pacientes_info
]

wavelets_a_testar = [None, "haar", "db4", "sym4"]
resumo_global = []

for w in wavelets_a_testar:
    nome_w = "Sem Wavelet (Baseline)" if w is None else f"SWT ({w})"
    print(f"\n====================================================")
    print(f"A avaliar: {nome_w}")
    print(f"====================================================")

    dados_pacientes = []
    for v in volumes:
        X, y = extrair_caracteristicas_volume(v["mri"], v["gt"], num_niveis=4, wavelet=w)
        dados_pacientes.append({"id": v["id"], "X": X, "y": y})

    dsc_folds, rec_folds, prec_folds, auc_folds = [], [], [], []

    for fold_idx in range(len(dados_pacientes)):
        teste = dados_pacientes[fold_idx]
        treino = [dados_pacientes[i] for i in range(len(dados_pacientes)) if i != fold_idx]

        X_treino = np.vstack([d["X"] for d in treino])
        y_treino = np.concatenate([d["y"] for d in treino])
        X_treino_bal, y_treino_bal = balancear_dados_treino(X_treino, y_treino, proporcao_fundo=2.0)

        rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
        rf.fit(X_treino_bal, y_treino_bal)

        y_pred = rf.predict(teste["X"])
        y_proba = rf.predict_proba(teste["X"])

        m = calcular_metricas_completas(teste["y"], y_pred, y_proba)

        dsc_folds.append(m["DSC"]["Media"])
        rec_folds.append(m["Recall"]["Media"])
        prec_folds.append(m["Precision"]["Media"])
        auc_folds.append(m["AUC"]["Media"])

        print(
            f"  {teste['id']} -> "
            f"DSC: {m['DSC']['Media']*100:.2f}% "
            f"(RV:{m['DSC']['RV']*100:.1f}%, MYO:{m['DSC']['MYO']*100:.1f}%, LV:{m['DSC']['LV']*100:.1f}%) | "
            f"Rec: {m['Recall']['Media']*100:.2f}% | "
            f"Prec: {m['Precision']['Media']*100:.2f}% | "
            f"AUC: {m['AUC']['Media']:.4f}"
        )

    resumo_global.append({
        "Config": nome_w,
        "DSC": np.mean(dsc_folds) * 100,
        "Recall": np.mean(rec_folds) * 100,
        "Precision": np.mean(prec_folds) * 100,
        "AUC": np.mean(auc_folds),
    })

print("\n\n================ RESUMO COMPARATIVO (MÉDIA 3 FOLDS) ================")
print(f"{'Configuração':<25} | {'DSC (%)':>8} | {'Recall (%)':>10} | {'Prec (%)':>9} | {'AUC':>7}")
print("-" * 70)
for r in resumo_global:
    print(f"{r['Config']:<25} | {r['DSC']:>8.2f} | {r['Recall']:>10.2f} | {r['Precision']:>9.2f} | {r['AUC']:>7.4f}")