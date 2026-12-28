"""
Tarefa II - Treino com realimentação de erros e amostras de fronteira.

Cada variante junta amostras ao treino base da tarefa I (3200 píxeis por volume):
    base         nada
    aleatorias   +1000 sorteadas como na base (controlo: efeito de só ter mais dados)
    fronteiras   +1000 nas fronteiras entre estruturas e com o fundo, dos dois lados
    erros        +1000 mal classificadas pelo modelo base
    ambas        +500 de fronteira e +500 de erros
Só há ganho da realimentação se uma variante bater também o controlo.

Em cada fold externo, só com os pacientes de treino:
  1. 4 folds internos com o modelo base -> previsões OOF -> amostras mal classificadas.
     São erros em pacientes que o modelo não viu, não ruído memorizado.
  2. Para cada variante, novas previsões OOF -> limiar próprio (juntar amostras muda a
     proporção das classes, por isso o mesmo limiar não serve para todas).
  3. Treino final e avaliação nos pacientes de teste, com a morfologia escolhida na tarefa I.

    python tarefa2/realimentacao_cv.py          as cinco variantes
    python tarefa2/realimentacao_cv.py --doses  só 500 erros e só 500 fronteiras (correr depois)

O teste das doses separa duas explicações para o resultado de "ambas": a combinação, ou só o
facto de levar metade dos erros. As 500 amostras são as mesmas que entram em "ambas".

Saídas em resultados/tarefa2/: volumes.csv, fatias.csv, resumo.csv, comparacao.csv, pesos.csv
(com --doses, os mesmos nomes com o prefixo doses_)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from avaliacao import (PASTA_RESULTADOS, amostrar_treino, avaliar_volume, carregar_paciente, decidir,
                       descobrir_pacientes, escolher_pesos, guardar_csv, obter_folds,
                       para_volume, resumir)
from funcoes import extrair_caracteristicas_multiescala, pos_processar_morfologia

N_BASE = 3200          # píxeis de treino por volume, como na tarefa I
N_EXTRA = 1000         # píxeis acrescentados por volume
FRACAO_RESERVA = 0.30  # píxeis por volume onde se procuram erros; metade serve para o limiar
N_ARVORES = 100
N_ARVORES_OOF = 50     # modelos internos mais leves: só escolhem erros e limiares
PROFUNDIDADE = 15
VARIANTES = ["base", "aleatorias", "fronteiras", "erros", "ambas"]
VARIANTES_DOSES = ["base", "fronteiras_500", "erros_500"]   # a base repete-se para obter os erros


def mascara_fronteiras(gt):
    """Píxeis com um vizinho (4-vizinhança, na fatia) de outra classe: gradiente morfológico > 0."""
    cruz = ndimage.generate_binary_structure(2, 1)[:, :, None]
    return ndimage.grey_dilation(gt, footprint=cruz) != ndimage.grey_erosion(gt, footprint=cruz)


def caracteristicas(v):
    return extrair_caracteristicas_multiescala(v["mri"], v["centro"], v["espacamento"])[0]


def preparar_paciente(pac):
    """Extrai uma vez as características e guarda só os píxeis que podem ser precisos."""
    saida = []
    for v in carregar_paciente(pac):
        X, y = caracteristicas(v), v["y"]
        semente = int(pac["id"][-3:]) * 2 + (v["fase"] == "sistole")
        rng = np.random.default_rng(semente + 5000)
        front = np.flatnonzero(np.moveaxis(mascara_fronteiras(v["gt"]), -1, 0).ravel())
        idx = {
            "base": amostrar_treino(y, N_BASE, semente=semente),
            "aleatorias": amostrar_treino(y, N_EXTRA, semente=semente + 1000),
            "fronteiras": rng.choice(front, min(N_EXTRA, len(front)), replace=False),
            "reserva": rng.choice(len(y), int(FRACAO_RESERVA * len(y)), replace=False),
        }
        saida.append({"id": v["id"], **{k: (X[i], y[i]) for k, i in idx.items()}})
    return saida


def amostras_variante(vol, variante, erros):
    """Lista de (X, y) de um volume de treino para uma variante. erros: índices na reserva."""
    X_r, y_r = vol["reserva"]
    partes = [vol["base"]]
    if variante == "aleatorias":
        partes.append(vol["aleatorias"])
    if variante in ("fronteiras", "fronteiras_500", "ambas"):
        n = N_EXTRA if variante == "fronteiras" else N_EXTRA // 2
        partes.append((vol["fronteiras"][0][:n], vol["fronteiras"][1][:n]))
    if variante in ("erros", "erros_500", "ambas"):
        i = erros[: N_EXTRA if variante == "erros" else N_EXTRA // 2]
        partes.append((X_r[i], y_r[i]))
    return partes


def treinar(dados, ids, variante, erros, n_arvores):
    partes = [a for pid in ids for v in dados[pid]
              for a in amostras_variante(v, variante, None if erros is None else erros[v["id"]])]
    rf = RandomForestClassifier(n_estimators=n_arvores, max_depth=PROFUNDIDADE, n_jobs=-1, random_state=42)
    return rf.fit(np.vstack([x for x, _ in partes]), np.concatenate([y for _, y in partes]))


def prever_oof(dados, ids, variante, erros, semente, completa=False):
    """Probabilidades OOF na reserva (ou na primeira metade) de cada volume de treino."""
    proba = {}
    for tr, val in KFold(4, shuffle=True, random_state=semente).split(ids):
        rf = treinar(dados, ids[tr], variante, erros, N_ARVORES_OOF)
        for v in (v for pid in ids[val] for v in dados[pid]):
            X = v["reserva"][0]
            proba[v["id"]] = rf.predict_proba(X if completa else X[: len(X) // 2]).astype(np.float32)
    return proba


def pesos_de(dados, ids, proba):
    amostras = []
    for v in (v for pid in ids for v in dados[pid]):
        n = len(v["reserva"][1]) // 2
        amostras.append((v["reserva"][1][:n], proba[v["id"]][:n]))
    return escolher_pesos(amostras)


def testar_paciente(pac, modelos, pesos):
    linhas, fatias = [], []
    for v in carregar_paciente(pac):
        X = caracteristicas(v)
        for variante, rf in modelos.items():
            proba = rf.predict_proba(X).astype(np.float32)
            seg = pos_processar_morfologia(para_volume(decidir(proba, pesos[variante]), v["shape"]),
                                           usar_fecho=False)
            linha, f = avaliar_volume(v, proba, seg)
            linhas.append({"variante": variante, **linha})
            fatias += [{"variante": variante, **x} for x in f]
    return linhas, fatias


def comparar(tabela, pares):
    """Diferença de DSC por paciente (média das 2 fases) para cada par (variante, referência)."""
    por_pac = tabela.groupby(["variante", "paciente"]).DSC_Media.mean().unstack("variante") * 100
    linhas = []
    for a, ref in pares:
        d = por_pac[a] - por_pac[ref]
        linhas.append({"variante": a, "referencia": ref, "diferenca_media": d.mean(),
                       "diferenca_dp": d.std(), "pacientes_melhores": int((d > 0).sum()),
                       "n": len(d), "p_wilcoxon": wilcoxon(d).pvalue})
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    doses = "--doses" in sys.argv
    variantes = VARIANTES_DOSES if doses else VARIANTES
    pacientes = descobrir_pacientes()
    par = Parallel(n_jobs=-1)
    dados = {p["id"]: r for p, r in zip(pacientes, par(delayed(preparar_paciente)(p) for p in pacientes))}

    linhas, fatias, registo = [], [], []
    for i, (treino, teste) in enumerate(obter_folds(pacientes), 1):
        t0 = time.time()
        ids = np.array(sorted(treino))

        # 1. Erros OOF do modelo base, com o limiar já ajustado
        oof = {"base": prever_oof(dados, ids, "base", None, 100 + i, completa=True)}
        w_base = pesos_de(dados, ids, oof["base"])
        erros = {}
        for v in (v for pid in ids for v in dados[pid]):
            mal = np.flatnonzero(decidir(oof["base"][v["id"]], w_base) != v["reserva"][1])
            erros[v["id"]] = np.random.default_rng(i).permutation(mal)[:N_EXTRA]
        n_erros = np.array([len(e) for e in erros.values()])

        # 2. Limiar próprio de cada variante
        for variante in variantes[1:]:
            oof[variante] = prever_oof(dados, ids, variante, erros, 100 + i)
        w = par(delayed(pesos_de)({pid: [{"id": v["id"], "reserva": (None, v["reserva"][1])} for v in dados[pid]]
                                   for pid in ids}, ids, oof[x]) for x in variantes[1:])
        pesos = dict(zip(variantes, [w_base, *w]))
        del oof

        # 3. Modelos finais e teste
        modelos = {x: treinar(dados, ids, x, erros, N_ARVORES).set_params(n_jobs=1) for x in variantes}
        for l, f in par(delayed(testar_paciente)(p, modelos, pesos) for p in pacientes if p["id"] in teste):
            linhas += [{"fold": i, **x} for x in l]
            fatias += [{"fold": i, **x} for x in f]
        for x in variantes:
            registo.append({"fold": i, "variante": x, "peso_RV": pesos[x][1], "peso_MYO": pesos[x][2],
                            "peso_LV": pesos[x][3], "erros_por_volume_media": n_erros.mean(),
                            "erros_por_volume_min": n_erros.min()})
        t = pd.DataFrame(linhas)
        d = t[t.fold == i].groupby("variante").DSC_Media.mean() * 100
        print(f"Fold {i}/5: " + ", ".join(f"{x}={d[x]:.1f}" for x in variantes)
              + f" | erros/vol: média {n_erros.mean():.0f}, mín {n_erros.min()} [{time.time() - t0:.0f} s]", flush=True)

    tabela = pd.DataFrame(linhas)
    resumo = pd.concat([resumir(tabela[tabela.variante == x]).assign(variante=x) for x in variantes])
    print(resumo[resumo.fase == "ambas"].to_string(index=False))
    print(resumo[(resumo.fase != "ambas") & (resumo.estrutura.isin(["RV", "Media"]))].to_string(index=False))
    if doses:
        anterior = pd.read_csv(PASTA_RESULTADOS / "tarefa2" / "volumes.csv")
        # A base repetida tem de coincidir com a da execução principal (mesmas sementes)
        a, b = (t[t.variante == "base"].set_index("id").DSC_Media.sort_index() for t in (tabela, anterior))
        print(f"Diferença máxima entre as duas execuções da base: {(a - b).abs().max():.5f}")
        comp = comparar(pd.concat([tabela[tabela.variante != "base"], anterior]),
                        [("erros_500", "base"), ("fronteiras_500", "base"), ("erros_500", "erros"),
                         ("ambas", "erros_500"), ("ambas", "fronteiras_500")])
    else:
        comp = comparar(tabela, [(x, ref) for x in variantes[1:] for ref in ("base", "aleatorias") if x != ref])
    print(comp.round(3).to_string(index=False))
    for nome, t in [("volumes", tabela), ("fatias", fatias), ("resumo", resumo), ("comparacao", comp),
                    ("pesos", registo)]:
        guardar_csv(t, "tarefa2", f"doses_{nome}" if doses else nome)
