"""
Tarefa III - Figura das curvas ROC: melhor modelo individual vs. melhor ensemble (por DSC médio).
Lê os resultados de ensembles_cv.py; não treina nada.
Saída: resultados/tarefa3/roc.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from avaliacao import ESTRUTURAS, PASTA_RESULTADOS

COR_INDIVIDUAL, COR_ENSEMBLE = "#257de0", "#f47230"
TINTA, TINTA_2, GRELHA = "#191919", "#666666", "#e4e4e4"
NOMES = {"media": "Média", "media_pesada": "Média pesada", "stacking": "Stacking",
         "RF": "Random Forest", "ET": "ExtraTrees", "HGB": "Gradient boosting"}

if __name__ == "__main__":
    pasta = PASTA_RESULTADOS / "tarefa3"
    dsc = pd.read_csv(pasta / "volumes.csv").groupby("variante").DSC_Media.mean()
    individual = dsc[["RF", "ET", "HGB"]].idxmax()
    ensemble = dsc[["media", "media_pesada", "stacking"]].idxmax()   # o voto não dá curva ROC
    curvas = pd.read_csv(pasta / "roc.csv")
    aucs = pd.read_csv(pasta / "roc_auc.csv").set_index(["modelo", "estrutura"]).AUC

    fig, eixos = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    for ax, est in zip(eixos, ESTRUTURAS):
        for modelo, cor in ((individual, COR_INDIVIDUAL), (ensemble, COR_ENSEMBLE)):
            c = curvas[(curvas.modelo == modelo) & (curvas.estrutura == est) & (curvas.fpr > 0)]
            ax.plot(c.fpr, c.tpr, color=cor, lw=2, solid_capstyle="round",
                    label=f"{NOMES[modelo]} (AUC = {aucs[modelo, est]:.4f})")
        ax.set_xscale("log")   # quase toda a curva está abaixo de FPR = 0,1
        ax.set_xlim(1e-4, 1)
        ax.set_ylim(0, 1.01)
        ax.set_title(est, color=TINTA, fontsize=11, loc="left")
        ax.set_xlabel("Taxa de falsos positivos (escala log)", color=TINTA_2, fontsize=9)
        ax.grid(color=GRELHA, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TINTA_2, labelsize=8, length=0)
        for lado in ax.spines.values():
            lado.set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=8.5, labelcolor=TINTA)
    eixos[0].set_ylabel("Taxa de verdadeiros positivos", color=TINTA_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(pasta / "roc.pdf")
    if len(sys.argv) > 1:   # caminho opcional para uma cópia em PNG
        fig.savefig(sys.argv[1], dpi=200)
    print(f"{individual} vs. {ensemble}: guardado {pasta / 'roc.pdf'}")
