"""
Gera as figuras e as tabelas do anexo do relatório a partir de resultados/. Não treina nada.
    python relatorio/gerar_figuras.py
Saídas: relatorio/figuras/*.pdf e relatorio/tabelas/*.tex
"""
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch
from scipy import ndimage

from avaliacao import ESTRUTURAS, PASTA_RESULTADOS as RES, carregar_paciente, descobrir_pacientes
from funcoes import centro_movimento, detetar_circulo_hough_volume, normalizar_volume

FIG, TAB = RAIZ / "relatorio" / "figuras", RAIZ / "relatorio" / "tabelas"
AZUL, LARANJA, VERDE = "#257de0", "#f47230", "#00b894"
TINTA, TINTA_2, GRELHA = "#191919", "#666666", "#e4e4e4"


def pt(x, casas=1):
    return "--" if pd.isna(x) else f"{x:.{casas}f}".replace(".", ",")


def limpar(ax):
    ax.grid(color=GRELHA, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TINTA_2, labelsize=8, length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)


def fig_sistema():
    caixas = ["Diástole e\nsístole", "Contraste e\nlocalização\ndo coração", "20 caracte-\nrísticas\npor píxel",
              "RF, Extra-\nTrees e grad.\nboosting", "Stacking e\nlimiar", "Graph cuts\n(MRF)", "Morfologia"]
    fig, ax = plt.subplots(figsize=(8.4, 1.05))
    for i, texto in enumerate(caixas):
        ax.add_patch(FancyBboxPatch((i * 1.25, 0), 1, 0.8, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="#eef4fc", ec=AZUL, lw=1))
        ax.text(i * 1.25 + 0.5, 0.4, texto, ha="center", va="center", fontsize=8, color=TINTA)
        if i:
            ax.annotate("", (i * 1.25 - 0.02, 0.4), (i * 1.25 - 0.23, 0.4),
                        arrowprops=dict(arrowstyle="-|>", color=TINTA_2, lw=1, shrinkA=0, shrinkB=0))
    ax.set_xlim(-0.03, 8.53)
    ax.set_ylim(-0.03, 0.83)
    ax.axis("off")
    fig.savefig(FIG / "sistema.pdf", bbox_inches="tight", pad_inches=0.02)


def fig_localizacao(paciente):
    """Um paciente em que o Hough original falha: movimento entre fases e círculo escolhido."""
    a, b = carregar_paciente(next(p for p in descobrir_pacientes() if p["id"] == paciente))
    z = a["shape"][2] // 2
    my, mx = centro_movimento(a["mri"], b["mri"], a["espacamento"])
    cx, cy, r = detetar_circulo_hough_volume(normalizar_volume(a["bruto"]))
    fig, eixos = plt.subplots(1, 3, figsize=(8.4, 3.1), layout="constrained")
    movimento = ndimage.gaussian_filter(np.abs(a["mri"] - b["mri"])[:, :, z], 1)
    for ax, img, t in zip(eixos, (a["mri"][:, :, z], b["mri"][:, :, z], movimento),
                          ("Diástole", "Sístole", "|Diástole − sístole|")):
        ax.imshow(img, cmap="gray")
        ax.set_title(t, fontsize=10, color=TINTA)
        ax.axis("off")
    eixos[2].plot(mx, my, "+", color=LARANJA, ms=14, mew=2.5)
    ny, nx, nr = a["centro"]
    eixos[0].add_patch(Circle((cx, cy), r, fill=False, ec=LARANJA, lw=2, ls="--"))
    eixos[0].add_patch(Circle((nx, ny), nr, fill=False, ec=AZUL, lw=2))
    fig.savefig(FIG / "localizacao.pdf", dpi=200)


def fig_roc():
    curvas = pd.read_csv(RES / "tarefa3" / "roc.csv")
    aucs = pd.read_csv(RES / "tarefa3" / "roc_auc.csv").set_index(["modelo", "estrutura"]).AUC
    for nome, log in (("roc", True), ("roc_linear", False)):
        fig, eixos = plt.subplots(1, 3, figsize=(8.4, 3.1), sharey=True)
        for ax, est in zip(eixos, ESTRUTURAS):
            for modelo, rotulo, cor in (("HGB", "Gradient boosting", AZUL), ("stacking", "Stacking", LARANJA)):
                c = curvas[(curvas.modelo == modelo) & (curvas.estrutura == est)]
                c = c[c.fpr > 0] if log else c
                ax.plot(c.fpr, c.tpr, color=cor, lw=2, label=f"{rotulo} (AUC {pt(aucs[modelo, est], 4)})")
            if log:
                ax.set_xscale("log")
                ax.set_xlim(1e-4, 1)
            else:
                ax.xaxis.set_major_formatter(lambda x, _: pt(x))
            ax.yaxis.set_major_formatter(lambda x, _: pt(x))
            ax.set_ylim(0, 1.01)
            ax.set_title(est, fontsize=10, color=TINTA, loc="left")
            ax.set_xlabel("Taxa de falsos positivos" + (" (escala log)" if log else ""), fontsize=8.5, color=TINTA_2)
            limpar(ax)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=8, labelcolor=TINTA)
        eixos[0].set_ylabel("Taxa de verdadeiros positivos", fontsize=8.5, color=TINTA_2)
        fig.tight_layout()
        fig.savefig(FIG / f"{nome}.pdf")


def fig_lambda():
    t = pd.read_csv(RES / "tarefa4" / "lambda_oof.csv")
    t = 100 * t[t.classificador == "stacking"].groupby(["variante", "lambda"]).DSC.mean()
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for v, rotulo, cor, marca in (("potts", "Potts", AZUL, "o"), ("contraste", "Contraste", LARANJA, "s"),
                                  ("anatomico", "Anatómico", VERDE, "^")):
        ax.plot(t[v].index, t[v], color=cor, lw=2, marker=marca, ms=6, label=rotulo)
    ax.axhline(t["sem_mrf"].iloc[0], color=TINTA_2, lw=1.5, ls="--", label="Sem MRF")
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0,25", "0,5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("λ", fontsize=9, color=TINTA_2)
    ax.set_ylabel("DSC médio (%)", fontsize=9, color=TINTA_2)
    limpar(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TINTA, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "lambda.pdf")


def tabelas_volumes():
    """Métricas por volume de teste: melhor modelo individual e sistema final, por fase."""
    t3 = pd.read_csv(RES / "tarefa3" / "volumes.csv")
    t4 = pd.read_csv(RES / "tarefa4" / "volumes.csv")
    # Os cortes não dão probabilidades: o AUC do sistema final é o do stacking
    final = t4[t4.variante == "stacking+potts"].merge(
        t3[t3.variante == "stacking"][["id"] + [f"AUC_{e}" for e in ESTRUTURAS]], on="id")
    colunas = [f"{m}_{e}" for e in ESTRUTURAS for m in ("DSC", "Recall", "Precision", "AUC")]
    for nome, t in (("hgb", t3[t3.variante == "HGB"]), ("final", final)):
        for fase in ("diastole", "sistole"):
            f = t[t.fase == fase].sort_values("paciente")
            assert len(f) == 40
            linhas = [r"\begin{tabular}{l" + "|cccc" * 3 + "}", r"\toprule",
                      "& " + " & ".join(rf"\multicolumn{{4}}{{c{'|' if e != 'LV' else ''}}}{{{e}}}" for e in ESTRUTURAS) + r" \\",
                      "Paciente" + " & DSC & Rec. & Prec. & AUC" * 3 + r" \\", r"\midrule"]
            linhas += [r.paciente[-3:] + " & " + " & ".join(pt(100 * getattr(r, c)) for c in colunas) + r" \\"
                       for r in f.itertuples()]
            linhas += [r"\midrule", "Média & " + " & ".join(pt(100 * f[c].mean()) for c in colunas) + r" \\",
                       r"\bottomrule", r"\end{tabular}"]
            (TAB / f"volumes_{nome}_{fase}.tex").write_text("\n".join(linhas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    loc = pd.read_csv(RES / "tarefa1" / "localizacao.csv").set_index("paciente")
    exemplo = loc.hough_diastole.idxmax()
    print("Exemplo da localização:", exemplo, loc.loc[exemplo].round(1).to_dict())
    fig_sistema()
    fig_localizacao(exemplo)
    fig_roc()
    fig_lambda()
    tabelas_volumes()
    for f in ("fatias_melhores", "fatias_piores"):
        shutil.copy(RES / "tarefa4" / f"{f}.pdf", FIG)
