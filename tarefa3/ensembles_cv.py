"""
Tarefa III - Ensembles: topologias, estratégias e validação cruzada.

Topologias (mesmas amostras de treino, a variante "ambas" da tarefa II):
    RF      Random Forest: árvores independentes, bootstrap, melhor corte
    ET      ExtraTrees: árvores independentes, cortes sorteados
    HGB     Gradient boosting: árvores em sequência, cada uma corrige as anteriores
Estratégias de combinação:
    voto          cada modelo decide com o seu limiar; maioria (empate a três: média)
    media         média das probabilidades
    media_pesada  média com um peso por modelo, escolhido em OOF
    stacking      regressão logística sobre as probabilidades dos três, treinada em OOF

Em cada fold externo, pesos, combinador e limiares usam só previsões OOF (4 folds internos por
paciente) dos pacientes de treino. Os pacientes de teste só servem para medir.

Saídas em resultados/tarefa3/: volumes.csv, fatias.csv, resumo.csv, comparacao.csv,
parametros.csv, diversidade.csv, roc.csv (curvas) e roc_auc.csv
"""
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold

from avaliacao import (ESTRUTURAS, avaliar_volume, carregar_paciente, decidir, descobrir_pacientes,
                       escolher_pesos, guardar_csv, obter_folds, para_volume, resumir)
from avaliacao import _dsc_medio
from funcoes import pos_processar_morfologia
from tarefa2.realimentacao_cv import (N_EXTRA, amostras_variante, caracteristicas, comparar,
                                      pesos_de, preparar_paciente, prever_oof)

VARIANTE_TREINO = "ambas"
MODELOS = ["RF", "ET", "HGB"]
ENSEMBLES = ["voto", "media", "media_pesada", "stacking"]
# Mesmo passo da grelha das tarefas I e II, mas até 6: o stacking é treinado com as proporções
# reais das classes, por isso o limiar ótimo pede pesos acima de 1
GRELHA_LIMIAR = np.geomspace(0.03, 1.5, 18)[0] * (50 ** (1 / 17)) ** np.arange(24)
FRACAO_ROC = 0.05   # píxeis sorteados por volume de teste para as curvas ROC conjuntas


def criar_modelo(nome, interno=False):
    """interno=True: metade das árvores em RF e ET, só para as previsões OOF."""
    n = 50 if interno else 100
    if nome == "RF":
        return RandomForestClassifier(n_estimators=n, max_depth=15, n_jobs=-1, random_state=42)
    if nome == "ET":
        return ExtraTreesClassifier(n_estimators=n, max_depth=20, n_jobs=-1, random_state=42)
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, early_stopping=False, random_state=42)


def conjunto_treino(dados, ids, erros):
    partes = [a for pid in ids for v in dados[pid]
              for a in amostras_variante(v, VARIANTE_TREINO, erros[v["id"]])]
    return np.vstack([x for x, _ in partes]), np.concatenate([y for _, y in partes])


def prever_oof_modelos(dados, ids, erros, semente):
    """{volume: {modelo: probabilidades OOF}} na primeira metade da reserva de cada volume."""
    proba = {v["id"]: {} for pid in ids for v in dados[pid]}
    for tr, val in KFold(4, shuffle=True, random_state=semente).split(ids):
        X, y = conjunto_treino(dados, ids[tr], erros)
        for nome in MODELOS:
            m = criar_modelo(nome, interno=True).fit(X, y)
            for v in (v for pid in ids[val] for v in dados[pid]):
                Xr = v["reserva"][0]
                proba[v["id"]][nome] = m.predict_proba(Xr[: len(Xr) // 2]).astype(np.float32)
    return proba


def entrada_stacking(p):
    """log-probabilidades dos três modelos lado a lado: 12 colunas."""
    return np.log(np.clip(np.hstack([p[m] for m in MODELOS]), 1e-3, 1))


def treinar_stacking(amostras, por_volume=5000):
    """amostras: [(y, {modelo: proba})]. Píxeis ao acaso, ou seja, com as proporções reais."""
    rng = np.random.default_rng(0)
    Xs, ys = [], []
    for y, p in amostras:
        i = rng.choice(len(y), min(por_volume, len(y)), replace=False)
        Xs.append(entrada_stacking({m: p[m][i] for m in MODELOS}))
        ys.append(y[i])
    return LogisticRegression(max_iter=500).fit(np.vstack(Xs), np.concatenate(ys))


def combinar(p, combinacao):
    """combinacao: tuplo de pesos dos modelos ou o classificador do stacking."""
    if isinstance(combinacao, tuple):
        return sum(w * p[m] for w, m in zip(combinacao, MODELOS)).astype(np.float32)
    return combinacao.predict_proba(entrada_stacking(p)).astype(np.float32)


def melhor_dsc_global(amostras, w):
    """DSC OOF de uma média pesada, com o melhor limiar global."""
    am = [(y, combinar(p, w)) for y, p in amostras]
    return max(_dsc_medio(am, (1, g, g, g)) for g in np.geomspace(0.1, 1.5, 8))


def ajustar(par, amostras):
    """Escolhe combinações e limiares com as amostras OOF [(y, {modelo: proba})]."""
    grelha = [tuple(k / 4 for k in t) for t in itertools.product(range(5), repeat=3) if sum(t) == 4]
    dsc = par(delayed(melhor_dsc_global)(amostras, w) for w in grelha)
    combinacoes = {m: tuple(float(m == x) for x in MODELOS) for m in MODELOS}
    combinacoes["media"] = (1 / 3, 1 / 3, 1 / 3)
    combinacoes["media_pesada"] = grelha[int(np.argmax(dsc))]
    combinacoes["stacking"] = treinar_stacking(amostras)
    limiares = par(delayed(escolher_pesos)([(y, combinar(p, c)) for y, p in amostras], grelha=GRELHA_LIMIAR)
                   for c in combinacoes.values())
    return combinacoes, dict(zip(combinacoes, limiares))


def votar(p, proba_media, limiares):
    votos = np.stack([decidir(p[m], limiares[m]) for m in MODELOS])
    a, b, c = votos
    empate = (a != b) & (a != c) & (b != c)
    return np.where(empate, decidir(proba_media, limiares["media"]), np.where(b == c, b, a)).astype(np.uint8)


def diversidade(y, decisoes):
    """Na zona do coração (GT ou alguma previsão > 0): erros de cada par de modelos."""
    zona = (y > 0) | np.any([d > 0 for d in decisoes.values()], axis=0)
    errado = {m: d[zona] != y[zona] for m, d in decisoes.items()}
    linha = {f"erro_{m}": e.mean() for m, e in errado.items()}
    for a, b in itertools.combinations(MODELOS, 2):
        linha[f"discordam_{a}_{b}"] = np.mean(decisoes[a][zona] != decisoes[b][zona])
    linha["todos_errados"] = np.mean(np.all(list(errado.values()), axis=0))
    return linha


def testar_paciente(pac, modelos, combinacoes, limiares):
    linhas, fatias, divers, roc = [], [], [], []
    for v in carregar_paciente(pac):
        X = caracteristicas(v)
        p = {m: modelos[m].predict_proba(X).astype(np.float32) for m in MODELOS}
        del X
        probas = {n: combinar(p, c) for n, c in combinacoes.items()}
        decisoes = {n: decidir(q, limiares[n]) for n, q in probas.items()}
        decisoes["voto"] = votar(p, probas["media"], limiares)
        info = {"id": v["id"], "paciente": v["paciente"], "fase": v["fase"]}
        divers.append({**info, **diversidade(v["y"], {m: decisoes[m] for m in MODELOS})})
        for nome, d in decisoes.items():
            seg = pos_processar_morfologia(para_volume(d, v["shape"]), usar_fecho=False)
            linha, f = avaliar_volume(v, probas.get(nome), seg)   # o voto não tem probabilidade: sem AUC
            linhas.append({"variante": nome, **linha})
            fatias += [{"variante": nome, **x} for x in f]
        i = np.random.default_rng(int(pac["id"][-3:])).choice(len(v["y"]), int(FRACAO_ROC * len(v["y"])), replace=False)
        roc.append((v["y"][i], {n: q[i] for n, q in probas.items()}))
    return linhas, fatias, divers, roc


def curvas_roc(roc):
    """Curvas ROC (um contra todos) com os píxeis de teste de todos os folds juntos."""
    y = np.concatenate([a for a, _ in roc])
    curvas, aucs = [], []
    for nome in roc[0][1]:
        p = np.concatenate([q[nome] for _, q in roc])
        for est, c in ESTRUTURAS.items():
            fpr, tpr, _ = roc_curve(y == c, p[:, c])
            eixo = np.unique(np.concatenate([[0], np.geomspace(1e-4, 1, 200)]))
            curvas.append(pd.DataFrame({"modelo": nome, "estrutura": est, "fpr": eixo,
                                        "tpr": np.interp(eixo, fpr, tpr)}))
            aucs.append({"modelo": nome, "estrutura": est, "AUC": roc_auc_score(y == c, p[:, c])})
    return pd.concat(curvas), pd.DataFrame(aucs)


if __name__ == "__main__":
    pacientes = descobrir_pacientes()
    par = Parallel(n_jobs=-1)
    dados = {p["id"]: r for p, r in zip(pacientes, par(delayed(preparar_paciente)(p) for p in pacientes))}
    todos = MODELOS + ENSEMBLES

    linhas, fatias, divers, roc, registo = [], [], [], [], []
    for i, (treino, teste) in enumerate(obter_folds(pacientes), 1):
        t0 = time.time()
        ids = np.array(sorted(treino))

        # 1. Erros OOF do modelo base (como na tarefa II)
        oof_base = prever_oof(dados, ids, "base", None, 100 + i, completa=True)
        w_base = pesos_de(dados, ids, oof_base)
        erros = {}
        for v in (v for pid in ids for v in dados[pid]):
            mal = np.flatnonzero(decidir(oof_base[v["id"]], w_base) != v["reserva"][1])
            erros[v["id"]] = np.random.default_rng(i).permutation(mal)[:N_EXTRA]
        del oof_base

        # 2. Previsões OOF das três topologias -> combinações e limiares
        oof = prever_oof_modelos(dados, ids, erros, 100 + i)
        amostras = [(v["reserva"][1][: len(v["reserva"][1]) // 2], oof[v["id"]]) for pid in ids for v in dados[pid]]
        combinacoes, limiares = ajustar(par, amostras)
        del oof, amostras

        # 3. Modelos finais e teste
        X, y = conjunto_treino(dados, ids, erros)
        modelos = {m: criar_modelo(m).fit(X, y) for m in MODELOS}
        for m in ("RF", "ET"):
            modelos[m].set_params(n_jobs=1)
        for l, f, d, r in par(delayed(testar_paciente)(p, modelos, combinacoes, limiares)
                              for p in pacientes if p["id"] in teste):
            linhas += [{"fold": i, **x} for x in l]
            fatias += [{"fold": i, **x} for x in f]
            divers += d
            roc += r
        for n, w in limiares.items():
            c = combinacoes[n]
            registo.append({"fold": i, "modelo": n, "limiar_RV": w[1], "limiar_MYO": w[2], "limiar_LV": w[3],
                            **({f"peso_{m}": k for m, k in zip(MODELOS, c)} if isinstance(c, tuple) else {})})
        t = pd.DataFrame(linhas)
        dsc = t[t.fold == i].groupby("variante").DSC_Media.mean() * 100
        print(f"Fold {i}/5: " + ", ".join(f"{x}={dsc[x]:.1f}" for x in todos)
              + f" | pesos {combinacoes['media_pesada']} [{time.time() - t0:.0f} s]", flush=True)

    tabela = pd.DataFrame(linhas)
    resumo = pd.concat([resumir(tabela[tabela.variante == x]).assign(variante=x) for x in todos])
    print(resumo[resumo.fase == "ambas"].to_string(index=False))
    print(resumo[(resumo.fase != "ambas") & resumo.estrutura.isin(["RV", "Media"])].to_string(index=False))
    medias = tabela.groupby("variante").DSC_Media.mean()
    melhor = medias[MODELOS].idxmax()
    comp = comparar(tabela, [(e, melhor) for e in ENSEMBLES] + [("ET", "RF"), ("HGB", "RF")])
    print(f"Melhor modelo individual: {melhor}\n{comp.round(3).to_string(index=False)}")
    divers = pd.DataFrame(divers)
    print((100 * divers.drop(columns=["id", "paciente", "fase"]).mean()).round(1).to_string())
    curvas, aucs = curvas_roc(roc)
    print(aucs.pivot(index="modelo", columns="estrutura", values="AUC").round(4).to_string())
    for nome, t in [("volumes", tabela), ("fatias", fatias), ("resumo", resumo), ("comparacao", comp),
                    ("parametros", registo), ("diversidade", divers), ("roc", curvas), ("roc_auc", aucs)]:
        guardar_csv(t, "tarefa3", nome, casas=7 if nome == "roc" else 4)
