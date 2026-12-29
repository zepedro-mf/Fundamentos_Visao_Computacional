"""
Tarefa IV - Onde se perde o DSC do melhor sistema (stacking + Potts)?

Corrige um tipo de erro de cada vez com a segmentação de referência e mede quanto sobe o DSC.
São tetos teóricos: mostram o peso de cada erro, não resultados do sistema.
Lê segmentacoes.npz. Saída: resultados/tarefa4/analise_erros.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from scipy import ndimage

from avaliacao import PASTA_RESULTADOS, descobrir_pacientes, guardar_csv, metricas_segmentacao
from file_io import load


def distancia_fronteira(gt, espacamento):
    """Distância em mm, dentro de cada fatia, à fronteira mais próxima entre classes."""
    d = np.full(gt.shape, np.inf)
    for z in range(gt.shape[2]):
        g = gt[:, :, z]
        if g.any():
            fronteira = ndimage.grey_dilation(g, size=3) != ndimage.grey_erosion(g, size=3)
            d[:, :, z] = ndimage.distance_transform_edt(~fronteira) * espacamento
    return d


if __name__ == "__main__":
    segmentacoes = np.load(PASTA_RESULTADOS / "tarefa4" / "segmentacoes.npz")
    linhas, rv = [], []
    for pac in descobrir_pacientes():
        for caminho, fase in zip(pac["gt"], ("diastole", "sistole")):
            gt, _, cab = load(caminho, header=True)
            gt = np.rint(gt).astype(np.uint8)
            pred = segmentacoes[f"{pac['id']}_{fase}"]
            posicao = np.broadcast_to(np.linspace(0, 1, gt.shape[2]), gt.shape)
            sem_rv = np.broadcast_to(~(gt == 1).any(axis=(0, 1)), gt.shape)
            d = distancia_fronteira(gt, float(cab.get_zooms()[0]))
            erro_rv = (gt != pred) & ((gt == 1) | (pred == 1))
            rv.append({"fase": fase, "erros": erro_rv.sum(), "sem_rv": (sem_rv & (pred == 1)).sum()})

            corrigir = {"nada": np.zeros(gt.shape, bool), "ápex (último quinto)": posicao > 0.8,
                        "RV em fatias sem RV": sem_rv & (pred == 1), "até 2 mm da fronteira": d <= 2,
                        "a mais de 2 mm": d > 2}
            for nome, m in corrigir.items():
                troca = np.where(gt == 1, 1, 0) if nome == "RV em fatias sem RV" else gt
                linhas.append({"corrigido": nome, **metricas_segmentacao(gt, np.where(m, troca, pred))})
    t = 100 * pd.DataFrame(linhas).groupby("corrigido", sort=False)[["DSC_RV", "DSC_MYO", "DSC_LV", "DSC_Media"]].mean()
    t["ganho"] = t.DSC_Media - t.DSC_Media["nada"]
    print(t.round(1).to_string())
    guardar_csv(t.reset_index(), "tarefa4", "analise_erros", casas=1)
    r = pd.DataFrame(rv).groupby("fase").sum()
    print("Erros do RV em fatias sem RV (%):", (100 * r.sem_rv / r.erros).round(1).to_dict())
