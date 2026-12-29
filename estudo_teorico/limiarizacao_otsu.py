"""
Estudo teórico - Até onde chegam os métodos mais simples? Limiarização de Otsu no LV.

Em cada fatia: janela de 60 mm à volta do centro detetado, limiar de Otsu nessa janela,
componente ligado (vizinhança-4) mais próximo do centro e preenchimento de buracos. Sem treino.
Os parâmetros foram fixados antes de ver os resultados; a referência só serve para medir.

Saídas: resultados/estudo_teorico/otsu_lv.csv e estudo_teorico/figuras/metodos_basicos.pdf
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage
from skimage.filters import threshold_otsu

from avaliacao import carregar_paciente, descobrir_pacientes, guardar_csv
from funcoes import detetar_bordas_canny

RAIO_MM = 60
EXEMPLO = "patient021"   # o mesmo da figura da localização no relatório de FVC
TINTA, AZUL, VERDE = "#191919", "#257de0", "#00b894"


def segmentar_lv(fatia, centro, espacamento):
    """Devolve (máscara do LV, máscara de Otsu na janela)."""
    yy, xx = np.mgrid[:fatia.shape[0], :fatia.shape[1]]
    d = np.hypot(yy - centro[0], xx - centro[1]) * espacamento
    janela = d <= RAIO_MM
    claro = janela & (fatia > threshold_otsu(fatia[janela]))
    rotulos, n = ndimage.label(claro)
    if n == 0:
        return claro, claro
    perto = np.unravel_index(np.where(claro, d, np.inf).argmin(), d.shape)
    return ndimage.binary_fill_holes(rotulos == rotulos[perto]), claro


def avaliar(pac):
    linhas = []
    for v in carregar_paciente(pac):
        lv = np.stack([segmentar_lv(v["mri"][:, :, z], v["centro"], v["espacamento"])[0]
                       for z in range(v["shape"][2])], axis=2)
        real = v["gt"] == 3
        tp = (lv & real).sum()
        linhas.append({"id": v["id"], "fase": v["fase"], "DSC_LV": 2 * tp / (lv.sum() + real.sum()),
                       "Recall_LV": tp / real.sum(), "Precision_LV": tp / max(lv.sum(), 1)})
    return linhas


def figura(pac):
    v = carregar_paciente(pac)[0]
    z = v["shape"][2] // 2
    fatia, c, meio = v["mri"][:, :, z], v["centro"], int(75 / v["espacamento"])
    lv, claro = segmentar_lv(fatia, c, v["espacamento"])
    j = tuple(slice(max(int(k) - meio, 0), int(k) + meio) for k in c[:2])
    fig, eixos = plt.subplots(1, 4, figsize=(8.4, 2.4), layout="constrained")
    for ax, img, t in zip(eixos, (fatia, detetar_bordas_canny(fatia), claro, fatia),
                          ("Imagem", "Canny", "Otsu", "LV: Otsu e referência")):
        ax.imshow(img[j], cmap="gray")
        ax.set_title(t, fontsize=9, color=TINTA)
        ax.axis("off")
    eixos[3].contour(lv[j], [0.5], colors=AZUL, linewidths=1.8)
    eixos[3].contour(v["gt"][:, :, z][j] == 3, [0.5], colors=VERDE, linewidths=1.8, linestyles="--")
    fig.savefig(RAIZ / "estudo_teorico" / "figuras" / "metodos_basicos.pdf", dpi=200)


if __name__ == "__main__":
    pacientes = descobrir_pacientes()
    t = pd.DataFrame([x for r in Parallel(n_jobs=-1)(delayed(avaliar)(p) for p in pacientes) for x in r])
    guardar_csv(t, "estudo_teorico", "otsu_lv")
    print((100 * t.groupby("fase")[["DSC_LV", "Recall_LV", "Precision_LV"]].mean()).round(1))
    print((100 * t[["DSC_LV", "Recall_LV", "Precision_LV"]].mean()).round(1).to_dict(),
          "mediana", round(100 * t.DSC_LV.median(), 1), "volumes < 50%:", int((t.DSC_LV < .5).sum()))
    print(t[t.id.str.startswith(EXEMPLO)])
    figura(next(p for p in pacientes if p["id"] == EXEMPLO))
