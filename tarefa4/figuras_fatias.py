"""
Tarefa IV - Figuras das melhores e das piores fatias do melhor sistema (stacking + Potts).
Lê os resultados de graph_cuts_cv.py e guardar_segmentacoes.py; não treina nada.

Só entram fatias com RV, MYO e LV na segmentação de referência, uma por paciente. Nas fatias
sem coração, qualquer píxel previsto dá DSC 0, o que diz pouco sobre a segmentação; ficam
contadas em dsc_fatias.csv, tal como o DSC por posição da base ao ápex.

Saídas em resultados/tarefa4/: fatias_melhores.pdf, fatias_piores.pdf, dsc_fatias.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from avaliacao import (ESTRUTURAS, PASTA_RESULTADOS, carregar_paciente, descobrir_pacientes,
                       guardar_csv, metricas_segmentacao)

SISTEMA = "stacking+potts"
N_FATIAS = 4
LADO_MM = 130   # lado da janela mostrada
CORES = {"RV": "#257de0", "MYO": "#f47230", "LV": "#00b894"}
TINTA, TINTA_2 = "#191919", "#666666"
FASES = {"diastole": "diástole", "sistole": "sístole"}


def pintar(ax, imagem, seg=None):
    rgb = np.repeat(imagem[..., None], 3, axis=2)
    if seg is not None:
        for est, c in ESTRUTURAS.items():
            m = seg == c
            rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(to_rgb(CORES[est]))
    ax.imshow(rgb, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for lado in ax.spines.values():
        lado.set_visible(False)


def figura(escolhidas, segmentacoes, por_id):
    fig, eixos = plt.subplots(len(escolhidas), 3, figsize=(6.3, 2.2 * len(escolhidas) + 0.5), layout="constrained")
    for linha, (_, f) in zip(eixos, escolhidas.iterrows()):
        vol = next(v for v in carregar_paciente(por_id[f.paciente]) if v["id"] == f.id)
        gt, seg = vol["gt"][:, :, f.fatia], segmentacoes[f.id][:, :, f.fatia]
        dsc = metricas_segmentacao(gt, seg)
        assert abs(dsc["DSC_Media"] - f.DSC_Media) < 0.002, f"{f.id} fatia {f.fatia}: DSC diferente do CSV"

        # Janela quadrada centrada na união da referência com a previsão
        ys, xs = np.nonzero((gt > 0) | (seg > 0))
        meio = max(LADO_MM / vol["espacamento"] / 2, np.ptp(ys) / 2 + 4, np.ptp(xs) / 2 + 4)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        j = (slice(max(int(cy - meio), 0), int(cy + meio)), slice(max(int(cx - meio), 0), int(cx + meio)))
        img = vol["mri"][:, :, f.fatia][j].astype(float)
        a, b = np.percentile(img, [1, 99])
        img = np.clip((img - a) / (b - a), 0, 1)

        pintar(linha[0], img)
        pintar(linha[1], img, gt[j])
        pintar(linha[2], img, seg[j])
        linha[0].set_ylabel(f"{f.paciente}, {FASES[f.fase]}\nfatia {f.fatia + 1} de {vol['shape'][2]}",
                            fontsize=8, color=TINTA)
        linha[2].set_xlabel(f"DSC médio {100 * dsc['DSC_Media']:.0f}%\n"
                            + "   ".join(f"{e} {100 * dsc[f'DSC_{e}']:.0f}" for e in ESTRUTURAS), fontsize=7.5, color=TINTA)
    for ax, t in zip(eixos[0], ("Imagem", "Referência", "Previsão")):
        ax.set_title(t, fontsize=10, color=TINTA)
    fig.legend(handles=[Patch(color=CORES[e], label=e) for e in ESTRUTURAS], loc="outside lower center",
               ncols=3, frameon=False, fontsize=9, labelcolor=TINTA)
    return fig


if __name__ == "__main__":
    pasta = PASTA_RESULTADOS / "tarefa4"
    t = pd.read_csv(pasta / "fatias.csv")
    t = t[t.variante == SISTEMA].copy()
    # O Recall só existe quando a estrutura está na referência
    t["estruturas"] = t[[f"Recall_{e}" for e in ESTRUTURAS]].notna().sum(axis=1)
    completas = t[t.estruturas == 3].copy()

    posicao = completas.fatia / t.groupby("id").fatia.max()[completas.id].to_numpy()   # 0 = base, 1 = ápex
    completas["grupo"] = pd.cut(posicao, [-0.01, 0.2, 0.4, 0.6, 0.8, 1],
                                labels=["base", "base-meio", "meio", "meio-ápex", "ápex"]).astype(str)
    grupos = [(g, completas[completas.grupo == g]) for g in ("base", "base-meio", "meio", "meio-ápex", "ápex")]
    grupos += [("três estruturas", completas), ("uma ou duas estruturas", t[t.estruturas.isin([1, 2])]),
               ("sem coração", t[t.estruturas == 0])]
    resumo = pd.DataFrame([{"grupo": g, "n": len(x), "com_DSC_0": int((x.DSC_Media == 0).sum()),
                            **{f"DSC_{e}": 100 * x[f"DSC_{e}"].mean() for e in (*ESTRUTURAS, "Media")}}
                           for g, x in grupos])
    print(resumo.round(1).to_string(index=False))
    guardar_csv(resumo, "tarefa4", "dsc_fatias", casas=1)

    segmentacoes = np.load(pasta / "segmentacoes.npz")
    por_id = {p["id"]: p for p in descobrir_pacientes()}
    for nome, crescente in (("piores", True), ("melhores", False)):
        escolhidas = completas.sort_values("DSC_Media", ascending=crescente).drop_duplicates("paciente").head(N_FATIAS)
        fig = figura(escolhidas, segmentacoes, por_id)
        fig.savefig(pasta / f"fatias_{nome}.pdf", dpi=200)
        if len(sys.argv) > 1:   # pasta opcional para cópias em PNG
            fig.savefig(Path(sys.argv[1]) / f"fatias_{nome}.png", dpi=200)
        print(f"Guardado: fatias_{nome}.pdf")
