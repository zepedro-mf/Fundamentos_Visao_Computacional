"""
Tarefa I - Random Forest com validação cruzada de 5 folds por paciente
(40 pacientes, diástole e sístole).

    python tarefa1/validacao_cruzada_rf.py            características revistas
    python tarefa1/validacao_cruzada_rf.py --antigas  características originais, mesma avaliação

Saídas em resultados/tarefa1/: rf_<config>_volumes.csv, _fatias.csv, _resumo.csv e
_importancias.csv
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier

from avaliacao import (amostrar_treino, avaliar_volume, carregar_paciente, descobrir_pacientes,
                       guardar_csv, metricas_segmentacao, obter_folds, para_volume, resumir)
from funcoes import (extrair_caracteristicas_multiescala, extrair_caracteristicas_volume,
                     gerar_nomes_caracteristicas, normalizar_volume, pos_processar_morfologia)

AMOSTRAS_POR_VOLUME = 3200   # 64 volumes de treino por fold: cerca de 200 mil píxeis
N_ARVORES = 100
PROFUNDIDADE = 15


def caracteristicas(vol, antigas=False):
    if not antigas:
        return extrair_caracteristicas_multiescala(vol["mri"], vol["centro"], vol["espacamento"])
    opcoes = dict(usar_canny_hough=True, usar_dist_radial=True, usar_local_std=True,
                  usar_dog=True, usar_hessiana=True)
    X = extrair_caracteristicas_volume(normalizar_volume(vol["bruto"]), sigma_fixo=2.0,
                                       num_niveis=3, wavelet=None, **opcoes)
    return X.astype(np.float32), gerar_nomes_caracteristicas(3, **opcoes)


def amostras_treino_paciente(pac, antigas):
    saida = []
    for v in carregar_paciente(pac):
        X, nomes = caracteristicas(v, antigas)
        semente = int(pac["id"][-3:]) * 2 + (v["fase"] == "sistole")
        idx = amostrar_treino(v["y"], AMOSTRAS_POR_VOLUME, semente=semente)
        saida.append((X[idx], v["y"][idx]))
    return saida, nomes


def testar_paciente(pac, rf, antigas):
    """Segmenta as duas fases de um paciente de teste e calcula as métricas."""
    linhas, fatias = [], []
    for v in carregar_paciente(pac):
        X, _ = caracteristicas(v, antigas)
        proba = rf.predict_proba(X).astype(np.float32)
        bruta = para_volume(rf.classes_[proba.argmax(axis=1)], v["shape"])
        final = pos_processar_morfologia(bruta)
        linha, f = avaliar_volume(v, proba, final)
        linha["DSC_Media_sem_morfologia"] = metricas_segmentacao(v["gt"], bruta)["DSC_Media"]
        linhas.append(linha)
        fatias += f
    return linhas, fatias


if __name__ == "__main__":
    antigas = "--antigas" in sys.argv
    config = "antigas" if antigas else "novas"
    pacientes = descobrir_pacientes()

    res = Parallel(n_jobs=-1)(delayed(amostras_treino_paciente)(p, antigas) for p in pacientes)
    amostras = {p["id"]: r[0] for p, r in zip(pacientes, res)}
    nomes = res[0][1]

    linhas, fatias, importancias = [], [], []
    for i, (treino, teste) in enumerate(obter_folds(pacientes), 1):
        t0 = time.time()
        partes = [a for pid in sorted(treino) for a in amostras[pid]]
        rf = RandomForestClassifier(n_estimators=N_ARVORES, max_depth=PROFUNDIDADE, n_jobs=-1, random_state=42)
        rf.fit(np.vstack([x for x, _ in partes]), np.concatenate([y for _, y in partes]))
        assert list(rf.classes_) == [0, 1, 2, 3]
        importancias.append(rf.feature_importances_)

        rf.set_params(n_jobs=1)  # paraleliza-se por paciente
        for l, f in Parallel(n_jobs=-1)(delayed(testar_paciente)(p, rf, antigas)
                                        for p in pacientes if p["id"] in teste):
            linhas += [{"fold": i, **x} for x in l]
            fatias += [{"fold": i, **x} for x in f]
        dsc = np.mean([x["DSC_Media"] for x in linhas if x["fold"] == i])
        print(f"Fold {i}/5: DSC médio = {100 * dsc:.1f}% [{time.time() - t0:.0f} s]", flush=True)

    tabela = pd.DataFrame(linhas)
    resumo = resumir(tabela)
    print(resumo.to_string(index=False))
    print(f"DSC médio sem morfologia: {100 * tabela.DSC_Media_sem_morfologia.mean():.1f}%")
    ordem = tabela.sort_values("DSC_Media")
    print("Piores: ", [(a, round(100 * b, 1)) for a, b in zip(ordem.id[:5], ordem.DSC_Media[:5])])
    print("Melhores:", [(a, round(100 * b, 1)) for a, b in zip(ordem.id[-5:], ordem.DSC_Media[-5:])])

    guardar_csv(tabela, "tarefa1", f"rf_{config}_volumes")
    guardar_csv(fatias, "tarefa1", f"rf_{config}_fatias")
    guardar_csv(resumo, "tarefa1", f"rf_{config}_resumo")
    imp = pd.DataFrame({"caracteristica": nomes, "importancia": np.mean(importancias, axis=0)})
    guardar_csv(imp.sort_values("importancia", ascending=False), "tarefa1", f"rf_{config}_importancias")
