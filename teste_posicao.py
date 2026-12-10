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
WAVELETS = [None, "sym4"]


def posicao_dos_pixeis(forma):
    """
    Posição de cada píxel em relação ao centro da imagem (vertical, horizontal),
    em fração do tamanho da imagem: 0 é o centro, -0.5 e 0.5 são os bordos.
    Segue a mesma ordem de extrair_caracteristicas_volume (fatia a fatia).
    Não usa a máscara, por isso pode ser aplicada ao doente de teste.
    """
    altura, largura, num_fatias = forma
    linhas, colunas = np.mgrid[0:altura, 0:largura]
    vertical = (linhas - (altura - 1) / 2) / altura
    horizontal = (colunas - (largura - 1) / 2) / largura
    uma_fatia = np.column_stack([vertical.ravel(), horizontal.ravel()])
    return np.tile(uma_fatia, (num_fatias, 1))


volumes = []
for n in ["001", "004", "005"]:
    base = f"mini_ACDC/patient{n}/patient{n}_frame01"
    volumes.append({
        "id": f"Patient {n}",
        "mri": normalizar_volume(load(f"{base}.nii.gz")),
        "gt": load(f"{base}_gt.nii.gz"),
    })

resumo = []
por_doente = {}  # Dice médio de cada doente (média das sementes)
configuracoes = [(w, pos) for w in WAVELETS for pos in (False, True)]

for w, com_posicao in configuracoes:
    nome_w = "Sem wavelet" if w is None else f"SWT ({w})"
    if com_posicao:
        nome_w += " + posição"
    print(f"\n===== {nome_w} =====")

    dados = []
    for v in volumes:
        X, y = extrair_caracteristicas_volume(v["mri"], v["gt"], num_niveis=4, wavelet=w)
        if com_posicao:
            X = np.hstack([X, posicao_dos_pixeis(v["mri"].shape)])
        dados.append({"id": v["id"], "X": X, "y": y})
    n_carac = dados[0]["X"].shape[1]
    print(f"Características: {n_carac}")

    por_semente = []  # uma linha por semente: média dos 3 folds
    por_doente[nome_w] = {d["id"]: [] for d in dados}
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
            por_doente[nome_w][teste["id"]].append(m["DSC"]["Media"])
            print(
                f"  semente {semente}, {teste['id']}: "
                f"RV {m['DSC']['RV']*100:.1f} | MYO {m['DSC']['MYO']*100:.1f} | "
                f"LV {m['DSC']['LV']*100:.1f}"
            )
        por_semente.append(np.mean(folds, axis=0))

    por_semente = np.array(por_semente)
    resumo.append((nome_w, n_carac, por_semente.mean(axis=0), por_semente[:, 3].std()))

print("\n===== RESUMO (média de 3 folds e 3 sementes) =====")
print(f"{'Configuração':<24} {'N':>3} {'RV':>6} {'MYO':>6} {'LV':>6} "
      f"{'Dice média ± desvio':>20} {'Recall':>7} {'Prec':>6} {'AUC':>7}")
for nome, n, r, desvio in resumo:
    rv, myo, lv, dsc, rec, prec = r[:6] * 100
    print(f"{nome:<24} {n:>3} {rv:>6.1f} {myo:>6.1f} {lv:>6.1f} "
          f"{dsc:>13.2f} ± {desvio*100:<4.2f} {rec:>7.1f} {prec:>6.1f} {r[6]:>7.4f}")

print("\n===== DICE MÉDIO POR DOENTE =====")
print(f"{'Configuração':<24}" + "".join(f"{v['id']:>14}" for v in volumes))
for nome, valores in por_doente.items():
    print(f"{nome:<24}" + "".join(f"{np.mean(valores[v['id']])*100:>14.1f}" for v in volumes))
