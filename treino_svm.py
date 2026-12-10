import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
    calcular_dice_score,
)
from funcoes_liem import calcular_metricas_completas

WAVELETS = [None, "sym4"]
SEMENTES = [0, 1, 2]
MAX_AMOSTRAS_TREINO = 6000

# (nome, parâmetros do SVC); None = SVM linear
CONFIGS = [
    ("Linear C=1", None),
    ("RBF C=1 gamma=scale", {"C": 1.0, "gamma": "scale"}),
    ("RBF C=10 gamma=scale", {"C": 10.0, "gamma": "scale"}),
    ("RBF C=1 gamma=0.01", {"C": 1.0, "gamma": 0.01}),
    ("RBF C=1 gamma=0.1", {"C": 1.0, "gamma": 0.1}),
]


def criar_svm(params, com_proba):
    if params is None:
        modelo = LinearSVC(C=1.0, max_iter=3000, random_state=42)
        if com_proba:
            modelo = CalibratedClassifierCV(modelo, cv=3)
    else:
        modelo = SVC(kernel="rbf", probability=com_proba, random_state=42, **params)
    return make_pipeline(StandardScaler(), modelo)  # normaliza só com o treino


def amostrar(doentes, semente):
    X = np.vstack([d["X"] for d in doentes])
    y = np.concatenate([d["y"] for d in doentes])
    X, y = balancear_dados_treino(X, y, proporcao_fundo=2.0, random_state=semente)
    if len(y) > MAX_AMOSTRAS_TREINO:
        X, _, y, _ = train_test_split(
            X, y, train_size=MAX_AMOSTRAS_TREINO, stratify=y, random_state=semente
        )
    return X, y


def escolher_config(treino, semente):
    """Escolhe C e gamma usando apenas os 2 doentes de treino."""
    notas = []
    for _, params in CONFIGS:
        dices = []
        for a, b in [(0, 1), (1, 0)]:
            modelo = criar_svm(params, com_proba=False)
            modelo.fit(*amostrar([treino[a]], semente))
            prev = modelo.predict(treino[b]["X"])
            dices.append(calcular_dice_score(treino[b]["y"], prev)["Media"])
        notas.append(np.mean(dices))
    return CONFIGS[int(np.argmax(notas))]


def medir(modelo, X_tr, y_tr, teste):
    t0 = time.time()
    modelo.fit(X_tr, y_tr)
    t1 = time.time()
    prev = modelo.predict(teste["X"])
    t2 = time.time()
    proba = modelo.predict_proba(teste["X"])
    m = calcular_metricas_completas(teste["y"], prev, proba)
    valores = [
        m["DSC"]["RV"], m["DSC"]["MYO"], m["DSC"]["LV"], m["DSC"]["Media"],
        m["Recall"]["Media"], m["Precision"]["Media"], m["AUC"]["Media"],
        t1 - t0, t2 - t1,
    ]
    return valores, proba


volumes = []
for n in ["001", "004", "005"]:
    base = f"mini_ACDC/patient{n}/patient{n}_frame01"
    volumes.append({
        "id": f"Patient {n}",
        "mri": normalizar_volume(load(f"{base}.nii.gz")),
        "gt": load(f"{base}_gt.nii.gz"),
    })

resumo = []
roc_y, roc_p = [], []

for w in WAVELETS:
    nome_w = w or "sem wavelet"
    print(f"\n===== {nome_w} =====")
    dados = []
    for v in volumes:
        X, y = extrair_caracteristicas_volume(v["mri"], v["gt"], num_niveis=4, wavelet=w)
        dados.append({"id": v["id"], "X": X, "y": y})

    linhas = {"SVM": [], "RF": []}
    for semente in SEMENTES:
        folds = {"SVM": [], "RF": []}
        for i, teste in enumerate(dados):
            treino = [d for j, d in enumerate(dados) if j != i]
            nome_cfg, params = escolher_config(treino, semente)
            print(f"  semente {semente}, {teste['id']}: escolhido {nome_cfg}")

            X_tr, y_tr = amostrar(treino, semente)
            valores, proba = medir(criar_svm(params, True), X_tr, y_tr, teste)
            folds["SVM"].append(valores)
            if w == WAVELETS[-1] and semente == SEMENTES[0]:
                roc_y.append(teste["y"])
                roc_p.append(proba)

            # RF com exatamente o mesmo treino, para comparar só o classificador
            rf = RandomForestClassifier(
                n_estimators=100, max_depth=15, n_jobs=-1, random_state=semente
            )
            folds["RF"].append(medir(rf, X_tr, y_tr, teste)[0])
        for k in linhas:
            linhas[k].append(np.mean(folds[k], axis=0))

    for k, v in linhas.items():
        v = np.array(v)
        resumo.append((f"{k}, {nome_w}", v.mean(axis=0), v[:, 3].std()))

print("\n===== RESUMO (média de 3 folds e 3 sementes) =====")
print(f"{'Modelo':<18} {'RV':>6} {'MYO':>6} {'LV':>6} {'Dice ± desvio':>14} "
      f"{'Recall':>7} {'Prec':>6} {'AUC':>7} {'treino s':>9} {'prev s':>7}")
for nome, r, desvio in resumo:
    rv, myo, lv, dsc, rec, prec = r[:6] * 100
    print(f"{nome:<18} {rv:>6.1f} {myo:>6.1f} {lv:>6.1f} {dsc:>7.2f} ± {desvio*100:<4.2f} "
          f"{rec:>7.1f} {prec:>6.1f} {r[6]:>7.4f} {r[7]:>9.1f} {r[8]:>7.1f}")

# Curva ROC do SVM (última wavelet, primeira semente, 3 doentes de teste juntos)
y_true, y_proba = np.concatenate(roc_y), np.vstack(roc_p)
plt.figure(figsize=(8, 6))
for classe, nome, cor in [(1, "RV", "blue"), (2, "MYO", "green"), (3, "LV", "red")]:
    fpr, tpr, _ = roc_curve((y_true == classe).astype(int), y_proba[:, classe])
    plt.plot(fpr, tpr, color=cor, lw=2, label=f"{nome} (AUC = {auc(fpr, tpr):.4f})")
plt.plot([0, 1], [0, 1], "k--", lw=1, label="Aleatório")
plt.xlabel("Taxa de falsos positivos")
plt.ylabel("Taxa de verdadeiros positivos")
plt.title(f"Curva ROC do SVM ({WAVELETS[-1] or 'sem wavelet'})")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_melhor_svm.png", dpi=150)
print("Curva ROC guardada em: roc_melhor_svm.png")
