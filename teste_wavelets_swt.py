import numpy as np
from sklearn.ensemble import RandomForestClassifier

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
)
from funcoes_liem import calcular_metricas_completas

SEMENTES = [0, 1, 2]
WAVELETS = [None, "haar", "db4", "sym4"]

volumes = []
for n in ["001", "004", "005"]:
    base = f"mini_ACDC/patient{n}/patient{n}_frame01"
    volumes.append({
        "id": f"Patient {n}",
        "mri": normalizar_volume(load(f"{base}.nii.gz")),
        "gt": load(f"{base}_gt.nii.gz"),
    })

resumo = []

for w in WAVELETS:
    nome_w = "Sem wavelet" if w is None else f"SWT ({w})"
    print(f"\n===== {nome_w} =====")

    dados = []
    for v in volumes:
        X, y = extrair_caracteristicas_volume(v["mri"], v["gt"], num_niveis=4, wavelet=w)
        dados.append({"id": v["id"], "X": X, "y": y})
    n_carac = dados[0]["X"].shape[1]
    print(f"Características: {n_carac}")

    por_semente = []  # uma linha por semente: média dos 3 folds
    for semente in SEMENTES:
        folds = []
        for i, teste in enumerate(dados):
            treino = [d for j, d in enumerate(dados) if j != i]
            X_tr = np.vstack([d["X"] for d in treino])
            y_tr = np.concatenate([d["y"] for d in treino])
            X_tr, y_tr = balancear_dados_treino(
                X_tr, y_tr, proporcao_fundo=2.0, random_state=semente
            )

            rf = RandomForestClassifier(
                n_estimators=100, max_depth=15, n_jobs=-1, random_state=semente
            )
            rf.fit(X_tr, y_tr)
            m = calcular_metricas_completas(
                teste["y"], rf.predict(teste["X"]), rf.predict_proba(teste["X"])
            )
            folds.append([
                m["DSC"]["RV"], m["DSC"]["MYO"], m["DSC"]["LV"], m["DSC"]["Media"],
                m["Recall"]["Media"], m["Precision"]["Media"], m["AUC"]["Media"],
            ])
            print(
                f"  semente {semente}, {teste['id']}: "
                f"RV {m['DSC']['RV']*100:.1f} | MYO {m['DSC']['MYO']*100:.1f} | "
                f"LV {m['DSC']['LV']*100:.1f}"
            )
        por_semente.append(np.mean(folds, axis=0))

    por_semente = np.array(por_semente)
    resumo.append((nome_w, n_carac, por_semente.mean(axis=0), por_semente[:, 3].std()))

print("\n===== RESUMO (média de 3 folds e 3 sementes) =====")
print(f"{'Configuração':<14} {'N':>3} {'RV':>6} {'MYO':>6} {'LV':>6} "
      f"{'Dice média ± desvio':>20} {'Recall':>7} {'Prec':>6} {'AUC':>7}")
for nome, n, r, desvio in resumo:
    rv, myo, lv, dsc, rec, prec = r[:6] * 100
    print(f"{nome:<14} {n:>3} {rv:>6.1f} {myo:>6.1f} {lv:>6.1f} "
          f"{dsc:>13.2f} ± {desvio*100:<4.2f} {rec:>7.1f} {prec:>6.1f} {r[6]:>7.4f}")
