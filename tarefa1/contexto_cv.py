"""
Tarefa I - Vale a pena dar ao classificador contexto temporal e das fatias vizinhas?

Configurações, todas somadas às 20 características atuais (a "base"):
    fase        1 coluna: 0 = diástole, 1 = sístole
    movimento   3 colunas: o mesmo píxel na outra fase (sigma 2), a diferença entre as fases
                (sigma 2) e o movimento médio à volta (sigma 8)
    vizinhas    4 colunas: média gaussiana (sigma 2 e 8) na fatia anterior e na seguinte.
                Nos extremos do volume repete-se a própria fatia
    todas       as 8 colunas

Só muda o que a Random Forest vê. Píxeis de treino, folds, limiar em OOF e morfologia são os da
variante "base" da tarefa II, que por isso tem de se repetir. Mede também o RV previsto em
fatias que não têm RV na referência, o erro que motivou o teste.

Saídas em resultados/tarefa1/: contexto_{volumes,resumo,comparacao}.csv
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from avaliacao import (PASTA_RESULTADOS, amostrar_treino, avaliar_volume, carregar_paciente, decidir,
                       descobrir_pacientes, escolher_pesos, guardar_csv, obter_folds, para_volume, resumir)
from funcoes import extrair_caracteristicas_multiescala, pos_processar_morfologia
from tarefa2.realimentacao_cv import (FRACAO_RESERVA, N_ARVORES, N_ARVORES_OOF, N_BASE, N_EXTRA,
                                      PROFUNDIDADE, comparar, mascara_fronteiras)

N_ATUAIS = 20
COLUNAS = {"base": [], "fase": [20], "movimento": [21, 22, 23], "vizinhas": [24, 25, 26, 27],
           "todas": list(range(20, 28))}
COLUNAS = {k: list(range(N_ATUAIS)) + v for k, v in COLUNAS.items()}


def contexto(v, outra):
    """8 colunas de contexto, com os píxeis fatia a fatia. Não usa o ground truth."""
    def suavizar(vol, sigma):
        return ndimage.gaussian_filter(vol, (sigma, sigma, 0))   # só dentro da fatia

    s2, s8 = suavizar(v["mri"], 2), suavizar(v["mri"], 8)
    outra_s2 = suavizar(outra["mri"], 2)
    antes = lambda a: np.concatenate([a[:, :, :1], a[:, :, :-1]], axis=2)
    depois = lambda a: np.concatenate([a[:, :, 1:], a[:, :, -1:]], axis=2)
    volumes = [np.full(v["shape"], float(v["fase"] == "sistole")),
               outra_s2, s2 - outra_s2, suavizar(np.abs(v["mri"] - outra["mri"]), 8),
               antes(s2), depois(s2), antes(s8), depois(s8)]
    return np.column_stack([np.moveaxis(a, -1, 0).ravel() for a in volumes]).astype(np.float32)


def volumes_com_caracteristicas(pac):
    vols = carregar_paciente(pac)
    for v, outra in zip(vols, vols[::-1]):
        X, nomes = extrair_caracteristicas_multiescala(v["mri"], v["centro"], v["espacamento"])
        assert len(nomes) == N_ATUAIS
        yield v, np.hstack([X, contexto(v, outra)])


def preparar_paciente(pac):
    """Os mesmos píxeis de treino e de escolha do limiar que na tarefa II."""
    saida = []
    for v, X in volumes_com_caracteristicas(pac):
        y = v["y"]
        semente = int(pac["id"][-3:]) * 2 + (v["fase"] == "sistole")
        rng = np.random.default_rng(semente + 5000)
        front = np.flatnonzero(np.moveaxis(mascara_fronteiras(v["gt"]), -1, 0).ravel())
        rng.choice(front, min(N_EXTRA, len(front)), replace=False)   # mantém o sorteio alinhado
        reserva = rng.choice(len(y), int(FRACAO_RESERVA * len(y)), replace=False)
        reserva = reserva[: len(reserva) // 2]
        base = amostrar_treino(y, N_BASE, semente=semente)
        saida.append({"base": (X[base], y[base]), "reserva": (X[reserva], y[reserva])})
    return saida


def treinar(dados, ids, colunas, n_arvores):
    vols = [v for pid in ids for v in dados[pid]]
    rf = RandomForestClassifier(n_estimators=n_arvores, max_depth=PROFUNDIDADE, n_jobs=-1, random_state=42)
    return rf.fit(np.vstack([v["base"][0][:, colunas] for v in vols]), np.concatenate([v["base"][1] for v in vols]))


def amostras_oof(dados, ids, colunas, semente):
    saida = []
    for tr, val in KFold(4, shuffle=True, random_state=semente).split(ids):
        rf = treinar(dados, ids[tr], colunas, N_ARVORES_OOF)
        saida += [(v["reserva"][1], rf.predict_proba(v["reserva"][0][:, colunas]).astype(np.float32))
                  for pid in ids[val] for v in dados[pid]]
    return saida


def testar_paciente(pac, modelos, pesos):
    linhas = []
    for v, X in volumes_com_caracteristicas(pac):
        sem_rv = ~(v["gt"] == 1).any(axis=(0, 1))
        for nome, rf in modelos.items():
            proba = rf.predict_proba(X[:, COLUNAS[nome]]).astype(np.float32)
            seg = pos_processar_morfologia(para_volume(decidir(proba, pesos[nome]), v["shape"]), usar_fecho=False)
            linha, _ = avaliar_volume(v, proba, seg)
            linhas.append({"variante": nome, **linha, "RV_inventado": int((seg[:, :, sem_rv] == 1).sum())})
    return linhas


if __name__ == "__main__":
    pacientes = descobrir_pacientes()
    par = Parallel(n_jobs=-1)
    dados = {p["id"]: r for p, r in zip(pacientes, par(delayed(preparar_paciente)(p) for p in pacientes))}

    linhas, importancias = [], []
    for i, (treino, teste) in enumerate(obter_folds(pacientes), 1):
        t0 = time.time()
        ids = np.array(sorted(treino))
        oof = {n: amostras_oof(dados, ids, c, 100 + i) for n, c in COLUNAS.items()}
        pesos = dict(zip(COLUNAS, par(delayed(escolher_pesos)(oof[n]) for n in COLUNAS)))
        modelos = {n: treinar(dados, ids, c, N_ARVORES).set_params(n_jobs=1) for n, c in COLUNAS.items()}
        importancias.append(modelos["todas"].feature_importances_)
        linhas += [{"fold": i, **x} for r in par(delayed(testar_paciente)(p, modelos, pesos)
                                                 for p in pacientes if p["id"] in teste) for x in r]
        t = pd.DataFrame(linhas)
        d = 100 * t[t.fold == i].groupby("variante").DSC_Media.mean()
        print(f"Fold {i}/5: " + ", ".join(f"{n}={d[n]:.1f}" for n in COLUNAS) + f" [{time.time() - t0:.0f} s]", flush=True)

    tabela = pd.DataFrame(linhas)
    t2 = pd.read_csv(PASTA_RESULTADOS / "tarefa2" / "volumes.csv").set_index(["variante", "id"]).DSC_Media["base"]
    aqui = tabela[tabela.variante == "base"].set_index("id").DSC_Media
    print(f"Base vs. tarefa II: diferença máxima de DSC {(aqui - t2).abs().max():.5f}")
    resumo = pd.concat([resumir(tabela[tabela.variante == n]).assign(variante=n) for n in COLUNAS])
    print(resumo[["variante", "fase", "estrutura", "DSC", "Recall", "Precision"]].pivot_table(
        index=["fase", "variante"], columns="estrutura", values="DSC", sort=False).to_string())
    print(tabela.groupby(["variante", "fase"], sort=False).RV_inventado.sum().unstack().to_string())
    comp = comparar(tabela, [(n, "base") for n in COLUNAS if n != "base"]
                    + [("todas", n) for n in ("fase", "movimento", "vizinhas")])
    print(comp.round(4).to_string(index=False))
    print("Importância das 8 colunas novas:", np.mean(importancias, axis=0)[N_ATUAIS:].round(3))
    for nome, t in [("volumes", tabela), ("resumo", resumo), ("comparacao", comp)]:
        guardar_csv(t, "tarefa1", f"contexto_{nome}")
