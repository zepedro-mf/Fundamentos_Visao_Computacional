"""
Tarefa IV - Guarda as segmentações de teste do melhor sistema (stacking + Potts), para as figuras.

Repete os 5 folds de graph_cuts_cv.py com as mesmas sementes e o lambda já escolhido
(resultados/tarefa4/lambdas.csv), e confirma que o DSC de cada volume é o de volumes.csv.
Saída: resultados/tarefa4/segmentacoes.npz, com um volume (H, W, fatias) por id
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from avaliacao import PASTA_RESULTADOS, descobrir_pacientes, metricas_segmentacao, obter_folds
from tarefa2.realimentacao_cv import preparar_paciente
from tarefa3.ensembles_cv import MODELOS, conjunto_treino, criar_modelo
from tarefa4.graph_cuts_cv import preparar_fold, prever_caixas, segmentar

CLASSIFICADOR, VARIANTE = "stacking", "potts"


def segmentar_paciente(pac, modelos, combinacao, limiares, lam):
    saida = []
    for vol in prever_caixas(pac, modelos):
        seg = segmentar(vol, combinacao, limiares, [(VARIANTE, lam)])[VARIANTE, lam]
        saida.append((vol["id"], seg, metricas_segmentacao(vol["gt"], seg)["DSC_Media"]))
    return saida


if __name__ == "__main__":
    pasta = PASTA_RESULTADOS / "tarefa4"
    lambdas = pd.read_csv(pasta / "lambdas.csv").set_index(["classificador", "variante", "fold"])["lambda"]
    volumes = pd.read_csv(pasta / "volumes.csv").set_index(["variante", "id"]).DSC_Media
    pacientes = descobrir_pacientes()
    par = Parallel(n_jobs=-1)
    dados = {p["id"]: r for p, r in zip(pacientes, par(delayed(preparar_paciente)(p) for p in pacientes))}

    segmentacoes, diferencas = {}, []
    for i, (treino, teste) in enumerate(obter_folds(pacientes), 1):
        t0 = time.time()
        ids = np.array(sorted(treino))
        erros, _, combinacoes, limiares = preparar_fold(par, dados, None, ids, i, com_caixas=False)
        X, y = conjunto_treino(dados, ids, erros)
        modelos = {m: criar_modelo(m).fit(X, y) for m in MODELOS}
        for m in ("RF", "ET"):
            modelos[m].set_params(n_jobs=1)
        for r in par(delayed(segmentar_paciente)(p, modelos, combinacoes[CLASSIFICADOR], limiares[CLASSIFICADOR],
                                                 lambdas[CLASSIFICADOR, VARIANTE, i])
                     for p in pacientes if p["id"] in teste):
            for id_, seg, dsc in r:
                segmentacoes[id_] = seg
                diferencas.append(abs(dsc - volumes[f"{CLASSIFICADOR}+{VARIANTE}", id_]))
        print(f"Fold {i}/5: diferença máxima de DSC {max(diferencas):.5f} [{time.time() - t0:.0f} s]", flush=True)
    np.savez_compressed(pasta / "segmentacoes.npz", **segmentacoes)
    print(f"Guardado: {len(segmentacoes)} volumes")
