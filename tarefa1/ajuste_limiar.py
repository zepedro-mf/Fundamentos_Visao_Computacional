"""
Ajuste do limiar de decisão e da morfologia, com validação cruzada encaixada.

O treino tem 1 píxel de coração para 2 de fundo, mas nas imagens o coração é só ~4%: a RF
prevê coração a mais. Comparam-se quatro regras de decisão (ver avaliacao.decidir):
    argmax            sem ajuste
    correcao_prior    pesos = proporção real / proporção no treino, medidas no GT de treino
    limiar_global     um só peso para as três estruturas, escolhido em OOF
    limiar_estrutura  um peso por estrutura, escolhido em OOF
Em cada fold externo, os pesos e a morfologia são escolhidos só com previsões OOF (4 folds
internos por paciente) dos pacientes de treino. Os de teste só servem para medir.

Saídas em resultados/tarefa1/: limiar_comparacao.csv, limiar_pesos.csv e
rf_limiar_{volumes,fatias,resumo}.csv
"""
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from avaliacao import (avaliar_volume, carregar_paciente, decidir, descobrir_pacientes,
                       escolher_pesos, guardar_csv, metricas_segmentacao, obter_folds,
                       para_volume, resumir)
from funcoes import pos_processar_morfologia
from validacao_cruzada_rf import (N_ARVORES, PROFUNDIDADE, amostras_treino_paciente,
                                  caracteristicas)

FRACAO_ESCOLHA = 0.15   # fração dos píxeis de cada volume OOF usada para escolher os pesos
MORFOLOGIAS = {
    "nenhuma": None,
    "maior_componente": dict(usar_fecho=False, preencher_buracos=False),
    "componente_buracos": dict(usar_fecho=False),
    "completa": dict(),
}


def treinar(amostras, ids):
    partes = [a for pid in sorted(ids) for a in amostras[pid]]
    rf = RandomForestClassifier(n_estimators=N_ARVORES, max_depth=PROFUNDIDADE, n_jobs=-1, random_state=42)
    rf.fit(np.vstack([x for x, _ in partes]), np.concatenate([y for _, y in partes]))
    return rf.set_params(n_jobs=1)  # a previsão é paralelizada por paciente


def aplicar_morfologia(vol, nome):
    opcoes = MORFOLOGIAS[nome]
    return vol if opcoes is None else pos_processar_morfologia(vol, **opcoes)


def prever_oof(pac, rf, pasta):
    """Guarda em disco as probabilidades OOF e devolve uma amostra para escolher os pesos."""
    saida = []
    for v in carregar_paciente(pac):
        proba = rf.predict_proba(caracteristicas(v)[0]).astype(np.float32)
        np.save(Path(pasta) / f"{v['id']}.npy", proba.astype(np.float16))
        rng = np.random.default_rng(int(pac["id"][-3:]))
        idx = rng.choice(len(proba), int(FRACAO_ESCOLHA * len(proba)), replace=False)
        saida.append({"id": v["id"], "gt": v["gt"], "amostra": (v["y"][idx], proba[idx])})
    return saida


def dsc_morfologias(item, pesos, pasta):
    proba = np.load(Path(pasta) / f"{item['id']}.npy").astype(np.float32)
    vol = para_volume(decidir(proba, pesos), item["gt"].shape)
    return {m: metricas_segmentacao(item["gt"], aplicar_morfologia(vol, m))["DSC_Media"] for m in MORFOLOGIAS}


def testar(pac, rf, regras, morf_escolhida):
    comparacao, finais, fatias = [], [], []
    for v in carregar_paciente(pac):
        proba = rf.predict_proba(caracteristicas(v)[0]).astype(np.float32)
        for regra, pesos in regras.items():
            vol = para_volume(decidir(proba, pesos), v["shape"])
            for m in MORFOLOGIAS:
                seg = aplicar_morfologia(vol, m)
                comparacao.append({"id": v["id"], "fase": v["fase"], "regra": regra, "morfologia": m,
                                   "escolhida": regra == "limiar_estrutura" and m == morf_escolhida,
                                   **metricas_segmentacao(v["gt"], seg)})
                if comparacao[-1]["escolhida"]:
                    linha, f = avaliar_volume(v, proba, seg)
                    finais.append(linha)
                    fatias += f
    return comparacao, finais, fatias


if __name__ == "__main__":
    pacientes = descobrir_pacientes()
    por_id = {p["id"]: p for p in pacientes}
    par = Parallel(n_jobs=-1)
    res = par(delayed(amostras_treino_paciente)(p, False) for p in pacientes)
    amostras = {p["id"]: r[0] for p, r in zip(pacientes, res)}

    comparacao, finais, fatias, registo = [], [], [], []
    for i, (treino, teste) in enumerate(obter_folds(pacientes), 1):
        t0 = time.time()
        ids_tr = np.array(sorted(treino))
        with tempfile.TemporaryDirectory() as pasta:
            oof = []
            for tr, val in KFold(4, shuffle=True, random_state=100 + i).split(ids_tr):
                rf = treinar(amostras, ids_tr[tr])
                oof += [v for r in par(delayed(prever_oof)(por_id[p], rf, pasta) for p in ids_tr[val]) for v in r]

            # Proporções reais (média por volume) e no treino, só com pacientes de treino
            real = np.mean([np.bincount(o["gt"].ravel(), minlength=4) / o["gt"].size for o in oof], axis=0)
            y_tr = np.concatenate([y for p in ids_tr for _, y in amostras[p]])
            prior = real / (np.bincount(y_tr, minlength=4) / len(y_tr))

            escolha = [o["amostra"] for o in oof]
            regras = {"argmax": (1, 1, 1, 1), "correcao_prior": tuple(prior / prior[0]),
                      "limiar_global": escolher_pesos(escolha, por_estrutura=False),
                      "limiar_estrutura": escolher_pesos(escolha)}
            dsc = pd.DataFrame(par(delayed(dsc_morfologias)({"id": o["id"], "gt": o["gt"]},
                                                            regras["limiar_estrutura"], pasta) for o in oof)).mean()
        morf = dsc.idxmax()

        for regra, w in regras.items():
            registo.append({"fold": i, "regra": regra, "peso_RV": w[1], "peso_MYO": w[2], "peso_LV": w[3],
                            "morfologia": morf if regra == "limiar_estrutura" else "",
                            "DSC_OOF": dsc[morf] if regra == "limiar_estrutura" else np.nan})

        rf = treinar(amostras, ids_tr)
        for c, l, f in par(delayed(testar)(por_id[p], rf, regras, morf) for p in sorted(teste)):
            comparacao += c
            finais += [{"fold": i, **x} for x in l]
            fatias += [{"fold": i, **x} for x in f]
        d = np.mean([x["DSC_Media"] for x in finais if x["fold"] == i])
        print(f"Fold {i}/5: pesos RV/MYO/LV = {np.round(regras['limiar_estrutura'][1:], 2)}, "
              f"morfologia = {morf}, DSC OOF = {100 * dsc[morf]:.1f}%, DSC teste = {100 * d:.1f}% "
              f"[{time.time() - t0:.0f} s]", flush=True)

    comparacao = pd.DataFrame(comparacao)
    colunas = ["DSC_RV", "DSC_MYO", "DSC_LV", "DSC_Media", "Recall_Media", "Precision_Media"]
    tab = 100 * comparacao.groupby(["regra", "morfologia"], sort=False)[colunas].mean()
    print(tab.round(1).to_string())
    resumo = resumir(pd.DataFrame(finais))
    print(resumo.to_string(index=False))
    guardar_csv(tab.reset_index(), "tarefa1", "limiar_comparacao")
    guardar_csv(registo, "tarefa1", "limiar_pesos")
    guardar_csv(finais, "tarefa1", "rf_limiar_volumes")
    guardar_csv(fatias, "tarefa1", "rf_limiar_fatias")
    guardar_csv(resumo, "tarefa1", "rf_limiar_resumo")
