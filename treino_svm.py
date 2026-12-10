import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_curve, auc

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
)
from funcoes_liem import calcular_metricas_completas

# 1. Configuração dos Pacientes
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

# Usar a melhor wavelet encontrada na Tarefa I (sym4)
MELHOR_WAVELET = "sym4"
MAX_AMOSTRAS_TREINO = 6000  # Limite para o SVM correr em poucos minutos

print(f"=== ETAPA 1: Carregar dados e extrair 17 features (SWT: {MELHOR_WAVELET}) ===")
dados_pacientes = []
for p in pacientes_info:
    print(f"A processar {p['id']}...")
    mri = normalizar_volume(load(p["mri"]))
    gt = load(p["gt"])
    X, y = extrair_caracteristicas_volume(mri, gt, num_niveis=4, wavelet=MELHOR_WAVELET)
    dados_pacientes.append({"id": p["id"], "X": X, "y": y})

# 2. Configurações de SVM a testar (Linear vs RBF com diferentes C e gamma)
configuracoes_svm = [
    (
        "SVM Linear (C=1.0)",
        lambda: CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, random_state=42), cv=3),
    ),
    (
        "SVM RBF (C=1.0, gamma=scale)",
        lambda: SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42),
    ),
    (
        "SVM RBF (C=10.0, gamma=scale)",
        lambda: SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42),
    ),
    (
        "SVM RBF (C=1.0, gamma=0.1)",
        lambda: SVC(kernel="rbf", C=1.0, gamma=0.1, probability=True, random_state=42),
    ),
]

resumo_global = []
melhor_dsc = -1.0
melhor_nome = ""
melhor_y_true_global = None
melhor_y_proba_global = None

# 3. Validação Cruzada (Leave-One-Patient-Out) para cada configuração
for nome_cfg, criar_modelo in configuracoes_svm:
    inicio = time.time()
    print(f"\n====================================================")
    print(f"A avaliar: {nome_cfg}")
    print(f"====================================================")

    dsc_folds, rec_folds, prec_folds, auc_folds = [], [], [], []
    y_true_todos, y_proba_todos = [], []

    for fold_idx in range(len(dados_pacientes)):
        teste = dados_pacientes[fold_idx]
        treino = [dados_pacientes[i] for i in range(len(dados_pacientes)) if i != fold_idx]

        # Juntar dados de treino e balancear fundo
        X_treino = np.vstack([d["X"] for d in treino])
        y_treino = np.concatenate([d["y"] for d in treino])
        X_treino_bal, y_treino_bal = balancear_dados_treino(X_treino, y_treino, proporcao_fundo=2.0)

        # Subamostragem estratificada para viabilizar o tempo de treino do SVM
        if len(y_treino_bal) > MAX_AMOSTRAS_TREINO:
            X_tr, _, y_tr, _ = train_test_split(
                X_treino_bal,
                y_treino_bal,
                train_size=MAX_AMOSTRAS_TREINO,
                stratify=y_treino_bal,
                random_state=42,
            )
        else:
            X_tr, y_tr = X_treino_bal, y_treino_bal

        # Normalizar features (fit APENAS no treino para evitar fuga de dados)
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(teste["X"])

        # Treinar e prever
        modelo = criar_modelo()
        modelo.fit(X_tr_scaled, y_tr)

        y_pred = modelo.predict(X_te_scaled)
        y_proba = modelo.predict_proba(X_te_scaled)

        m = calcular_metricas_completas(teste["y"], y_pred, y_proba)

        dsc_folds.append(m["DSC"]["Media"])
        rec_folds.append(m["Recall"]["Media"])
        prec_folds.append(m["Precision"]["Media"])
        auc_folds.append(m["AUC"]["Media"])

        y_true_todos.append(teste["y"])
        y_proba_todos.append(y_proba)

        print(
            f"  {teste['id']} -> "
            f"DSC: {m['DSC']['Media']*100:.2f}% "
            f"(RV:{m['DSC']['RV']*100:.1f}%, MYO:{m['DSC']['MYO']*100:.1f}%, LV:{m['DSC']['LV']*100:.1f}%) | "
            f"Rec: {m['Recall']['Media']*100:.2f}% | "
            f"Prec: {m['Precision']['Media']*100:.2f}% | "
            f"AUC: {m['AUC']['Media']:.4f}"
        )

    dsc_medio = float(np.mean(dsc_folds)) * 100
    tempo_total = time.time() - inicio
    print(f"  -> Tempo desta configuração: {tempo_total:.1f}s")

    resumo_global.append({
        "Config": nome_cfg,
        "DSC": dsc_medio,
        "Recall": float(np.mean(rec_folds)) * 100,
        "Precision": float(np.mean(prec_folds)) * 100,
        "AUC": float(np.mean(auc_folds)),
    })

    # Guardar os dados do melhor SVM para desenhar a curva ROC no fim
    if dsc_medio > melhor_dsc:
        melhor_dsc = dsc_medio
        melhor_nome = nome_cfg
        melhor_y_true_global = np.concatenate(y_true_todos)
        melhor_y_proba_global = np.vstack(y_proba_todos)

# 4. Tabela Comparativa Final
print("\n\n================ RESUMO COMPARATIVO SVM (MÉDIA 3 FOLDS) ================")
print(f"{'Configuração':<30} | {'DSC (%)':>8} | {'Recall (%)':>10} | {'Prec (%)':>9} | {'AUC':>7}")
print("-" * 75)
for r in resumo_global:
    print(f"{r['Config']:<30} | {r['DSC']:>8.2f} | {r['Recall']:>10.2f} | {r['Precision']:>9.2f} | {r['AUC']:>7.4f}")

print(f"\n>>> Melhor modelo SVM: {melhor_nome} (DSC médio: {melhor_dsc:.2f}%)")

# 5. Gerar e guardar a Curva ROC do Melhor Modelo SVM (para o Anexo do Relatório)
plt.figure(figsize=(8, 6))
classes = [(1, "RV (Ventrículo Direito)", "blue"), (2, "MYO (Miocárdio)", "green"), (3, "LV (Ventrículo Esquerdo)", "red")]

for classe_id, nome_classe, cor in classes:
    y_bin = (melhor_y_true_global == classe_id).astype(int)
    fpr, tpr, _ = roc_curve(y_bin, melhor_y_proba_global[:, classe_id])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=cor, lw=2, label=f"{nome_classe} (AUC = {roc_auc:.4f})")

plt.plot([0, 1], [0, 1], "k--", lw=1, label="Aleatório (AUC = 0.50)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("Taxa de Falsos Positivos (FPR)")
plt.ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)")
plt.title(f"Curva ROC - Melhor Modelo Individual ({melhor_nome})")
plt.legend(loc="lower right")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("roc_melhor_svm.png", dpi=150)
print("Curva ROC guardada em: roc_melhor_svm.png")
plt.show()