"""
Tarefa IV - Graph cuts sobre o melhor modelo individual (gradient boosting) e o melhor
ensemble (stacking) da tarefa III, com a mesma validação cruzada.

Variantes do termo de vizinhança (ver mrf.py):
    sem_mrf     decisão da tarefa III
    potts       vizinhos com classes diferentes custam sempre o mesmo
    contraste   custam menos quando há um contorno da imagem entre eles
    anatomico   contraste + LV encostado ao fundo ou ao RV custa o dobro

Em cada fold externo, o peso lambda de cada variante é o que dá melhor DSC nas previsões OOF
dos pacientes de treino. A morfologia final é igual em todas.

Os cortes dão classes e não probabilidades, por isso o AUC é o do classificador de partida.

Saídas em resultados/tarefa4/: volumes.csv, fatias.csv, resumo.csv, comparacao.csv,
lambdas.csv e lambda_oof.csv
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

from avaliacao import (PASTA_RESULTADOS, avaliar_volume, carregar_paciente, decidir,
                       descobrir_pacientes, guardar_csv, metricas_segmentacao, obter_folds, resumir)
from funcoes import pos_processar_morfologia
from tarefa2.realimentacao_cv import (N_EXTRA, caracteristicas, comparar, pesos_de,
                                      preparar_paciente, prever_oof)
from tarefa3.ensembles_cv import MODELOS, ajustar, combinar, conjunto_treino, criar_modelo
from tarefa4.mrf import V_ANATOMICO, V_POTTS, alpha_expansion, termo_dados, vizinhancas

CLASSIFICADORES = ["HGB", "stacking"]
VARIANTES = {"potts": (V_POTTS, False), "contraste": (V_POTTS, True), "anatomico": (V_ANATOMICO, True)}
LAMBDAS = [0.25, 0.5, 1, 2, 4, 8]
MARGEM = 8   # píxeis de fundo à volta da zona onde algum modelo dá P(coração) > 0,3


def caixa(zona):
    """Retângulo que contém a zona 2D, com margem. None se a zona for vazia."""
    ys, xs = np.flatnonzero(zona.any(axis=1)), np.flatnonzero(zona.any(axis=0))
    if len(ys) == 0:
        return None
    return (slice(max(ys[0] - MARGEM, 0), ys[-1] + MARGEM + 1), slice(max(xs[0] - MARGEM, 0), xs[-1] + MARGEM + 1))


def prever_caixas(pac, modelos):
    """
    Probabilidades dos três modelos, em cada fatia só na caixa à volta do coração previsto. Fora
    dela a decisão é sempre fundo, e os grafos ficam muito mais pequenos.
    """
    saida = []
    for v in carregar_paciente(pac):
        H, W, S = v["shape"]
        X = caracteristicas(v)
        p = {m: modelos[m].predict_proba(X).reshape(S, H, W, 4).astype(np.float32) for m in MODELOS}
        zona = np.any([1 - q[..., 0] > 0.3 for q in p.values()], axis=0)
        fatias = []
        for z in range(S):
            c = caixa(zona[z])
            if c is not None:
                fatias.append({"onde": (*c, z), "mri": v["mri"][(*c, z)],
                               "p": {m: q[z][c].reshape(-1, 4).astype(np.float16) for m, q in p.items()}})
        saida.append({**{k: v[k] for k in ("id", "paciente", "fase", "gt", "y", "shape")}, "fatias": fatias})
    return saida


def segmentar(vol, combinacao, limiares, variantes_lambdas, morfologia=True):
    """{(variante, lambda): segmentação do volume inteiro}, uma por par pedido e uma sem MRF."""
    saida = {k: np.zeros(vol["shape"], dtype=np.uint8) for k in [("sem_mrf", 0), *variantes_lambdas]}
    for f in vol["fatias"]:
        proba = combinar({m: q.astype(np.float32) for m, q in f["p"].items()}, combinacao)
        D = termo_dados(proba, limiares)
        saida["sem_mrf", 0][f["onde"]] = decidir(proba, limiares).reshape(f["mri"].shape)
        grafos = {c: vizinhancas(f["mri"], c) for c in (False, True)}
        for nome, lam in variantes_lambdas:
            V, contraste = VARIANTES[nome]
            x = alpha_expansion(D, *grafos[contraste], V, lam)
            saida[nome, lam][f["onde"]] = x.reshape(f["mri"].shape)
    if morfologia:
        saida = {k: pos_processar_morfologia(s, usar_fecho=False) for k, s in saida.items()}
    return saida


def dsc_lambdas(vol, combinacoes, limiares):
    """DSC de todos os pares (variante, lambda) num volume OOF."""
    pares = [(n, lam) for n in VARIANTES for lam in LAMBDAS]
    return [{"classificador": c, "variante": n, "lambda": lam, "id": vol["id"],
             "DSC": metricas_segmentacao(vol["gt"], s)["DSC_Media"]}
            for c in CLASSIFICADORES
            for (n, lam), s in segmentar(vol, combinacoes[c], limiares[c], pares).items()]


def testar_paciente(pac, modelos, combinacoes, limiares, lambdas):
    linhas, fatias = [], []
    for vol in prever_caixas(pac, modelos):
        for c in CLASSIFICADORES:
            pares = [(n, lambdas[c, n]) for n in VARIANTES]
            brutas = segmentar(vol, combinacoes[c], limiares[c], pares, morfologia=False)
            for (n, _), s in brutas.items():
                linha, f = avaliar_volume(vol, None, pos_processar_morfologia(s, usar_fecho=False))
                linha["DSC_Media_sem_morfologia"] = metricas_segmentacao(vol["gt"], s)["DSC_Media"]
                nome = {"variante": f"{c}+{n}", "classificador": c, "mrf": n}
                linhas.append({**nome, **linha})
                fatias += [{**nome, **x} for x in f]
    return linhas, fatias


def preparar_fold(par, dados, por_id, ids, i, com_caixas=True):
    """
    Repete a tarefa III só com os pacientes de treino: erros, previsões OOF, combinações e
    limiares. Devolve também as caixas OOF completas, para escolher lambda (com_caixas=False
    dispensa-as, se lambda já estiver escolhido).
    """
    oof = prever_oof(dados, ids, "base", None, 100 + i, completa=True)
    w_base = pesos_de(dados, ids, oof)
    erros = {}
    for v in (v for pid in ids for v in dados[pid]):
        mal = np.flatnonzero(decidir(oof[v["id"]], w_base) != v["reserva"][1])
        erros[v["id"]] = np.random.default_rng(i).permutation(mal)[:N_EXTRA]

    proba = {v["id"]: {} for pid in ids for v in dados[pid]}
    caixas = []
    for tr, val in KFold(4, shuffle=True, random_state=100 + i).split(ids):
        X, y = conjunto_treino(dados, ids[tr], erros)
        modelos = {m: criar_modelo(m, interno=True).fit(X, y) for m in MODELOS}
        for v in (v for pid in ids[val] for v in dados[pid]):
            Xr = v["reserva"][0]
            for m in MODELOS:
                proba[v["id"]][m] = modelos[m].predict_proba(Xr[: len(Xr) // 2]).astype(np.float32)
        if not com_caixas:
            continue
        for m in ("RF", "ET"):
            modelos[m].set_params(n_jobs=1)
        caixas += [c for r in par(delayed(prever_caixas)(por_id[p], modelos) for p in ids[val]) for c in r]
    amostras = [(v["reserva"][1][: len(v["reserva"][1]) // 2], proba[v["id"]]) for pid in ids for v in dados[pid]]
    return erros, caixas, *ajustar(par, amostras)


if __name__ == "__main__":
    pacientes = descobrir_pacientes()
    por_id = {p["id"]: p for p in pacientes}
    par = Parallel(n_jobs=-1)
    dados = {p["id"]: r for p, r in zip(pacientes, par(delayed(preparar_paciente)(p) for p in pacientes))}

    linhas, fatias, registo, curvas = [], [], [], []
    for i, (treino, teste) in enumerate(obter_folds(pacientes), 1):
        t0 = time.time()
        ids = np.array(sorted(treino))
        erros, caixas, combinacoes, limiares = preparar_fold(par, dados, por_id, ids, i)
        t1 = time.time()

        # Lambda de cada variante, só com previsões OOF de pacientes de treino
        oof = pd.DataFrame([l for r in par(delayed(dsc_lambdas)(c, combinacoes, limiares) for c in caixas) for l in r])
        media = oof.groupby(["classificador", "variante", "lambda"]).DSC.mean()
        lambdas = {(c, n): media[c, n].idxmax() for c in CLASSIFICADORES for n in VARIANTES}
        curvas.append(media.reset_index().assign(fold=i))
        registo += [{"fold": i, "classificador": c, "variante": n, "lambda": lam, "DSC_OOF": media[c, n, lam],
                     "DSC_OOF_sem_mrf": media[c, "sem_mrf", 0]} for (c, n), lam in lambdas.items()]
        del caixas
        t2 = time.time()

        X, y = conjunto_treino(dados, ids, erros)
        modelos = {m: criar_modelo(m).fit(X, y) for m in MODELOS}
        for m in ("RF", "ET"):
            modelos[m].set_params(n_jobs=1)
        for l, f in par(delayed(testar_paciente)(p, modelos, combinacoes, limiares, lambdas)
                        for p in pacientes if p["id"] in teste):
            linhas += [{"fold": i, **x} for x in l]
            fatias += [{"fold": i, **x} for x in f]
        t = pd.DataFrame(linhas)
        d = t[t.fold == i].groupby("variante", sort=False).DSC_Media.mean() * 100
        print(f"Fold {i}/5: " + ", ".join(f"{k}={x:.1f}" for k, x in d.items()) + f" | lambdas {list(lambdas.values())} "
              f"[treino {t1 - t0:.0f} s, lambda {t2 - t1:.0f} s, teste {time.time() - t2:.0f} s]", flush=True)

    tabela = pd.DataFrame(linhas)
    # A decisão sem MRF tem de repetir a tarefa III (mesmas sementes)
    t3 = pd.read_csv(PASTA_RESULTADOS / "tarefa3" / "volumes.csv").set_index(["variante", "id"]).DSC_Media
    for c in CLASSIFICADORES:
        aqui = tabela[tabela.variante == f"{c}+sem_mrf"].set_index("id").DSC_Media
        juntas = pd.concat([aqui, t3[c]], axis=1, join="inner")
        print(f"{c} sem MRF vs. tarefa III: diferença máxima de DSC {(juntas.iloc[:, 0] - juntas.iloc[:, 1]).abs().max():.5f}")

    nomes = list(tabela.variante.unique())
    resumo = pd.concat([resumir(tabela[tabela.variante == x]).assign(variante=x) for x in nomes])
    print(resumo[resumo.fase == "ambas"].to_string(index=False))
    print(resumo[(resumo.fase != "ambas") & (resumo.estrutura == "Media")].to_string(index=False))
    print((100 * tabela.groupby("variante", sort=False).DSC_Media_sem_morfologia.mean()).round(1).to_string())
    comp = comparar(tabela, [(f"{c}+{n}", f"{c}+sem_mrf") for c in CLASSIFICADORES for n in VARIANTES]
                    + [(f"{c}+{a}", f"{c}+{b}") for c in CLASSIFICADORES
                       for a, b in (("contraste", "potts"), ("anatomico", "contraste"))])
    print(comp.round(3).to_string(index=False))
    for nome, t in [("volumes", tabela), ("fatias", fatias), ("resumo", resumo), ("comparacao", comp),
                    ("lambdas", registo), ("lambda_oof", pd.concat(curvas))]:
        guardar_csv(t, "tarefa4", nome)
