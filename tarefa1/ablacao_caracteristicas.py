"""
Tarefa I - Ablação: quanto vale cada grupo de características.

Os mesmos folds, píxeis de treino e píxeis de teste são usados em todas as configurações;
só mudam as colunas dadas à Random Forest. Para ser rápido, a RF é mais leve do que a final
e o DSC é medido em 15% dos píxeis de cada volume, sorteados, sem morfologia. Serve para
comparar configurações; os números finais vêm de validacao_cruzada_rf.py.

    python tarefa1/ablacao_caracteristicas.py            retirar/juntar grupos -> ablacao.csv
    python tarefa1/ablacao_caracteristicas.py --escalas  cada tipo e cada escala -> tipos_escalas.csv
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier

from avaliacao import (amostrar_treino, carregar_paciente, descobrir_pacientes, guardar_csv,
                       metricas_segmentacao, obter_folds)
from funcoes import (extrair_caracteristicas_multiescala, extrair_caracteristicas_volume,
                     gerar_nomes_caracteristicas, normalizar_volume)

AMOSTRAS_POR_VOLUME = 2000
FRACAO_TESTE = 0.15


def amostras_paciente(pac):
    """Extrai todas as características e guarda só os píxeis sorteados de cada volume."""
    saida = []
    for v in carregar_paciente(pac):
        novas, nomes_novas = extrair_caracteristicas_multiescala(v["mri"], v["centro"], v["espacamento"])
        antigas = extrair_caracteristicas_volume(
            normalizar_volume(v["bruto"]), sigma_fixo=2.0, num_niveis=3, wavelet=None,
            usar_canny_hough=True, usar_dist_radial=True, usar_local_std=True,
            usar_dog=True, usar_hessiana=True)
        nomes_antigas = ["ant " + n for n in gerar_nomes_caracteristicas(
            3, usar_canny_hough=True, usar_dist_radial=True, usar_local_std=True,
            usar_dog=True, usar_hessiana=True)]
        H, W, S = v["shape"]
        yy, xx = np.mgrid[:H, :W]
        absolutas = np.column_stack([np.tile(xx.ravel() / W, S), np.tile(yy.ravel() / H, S)])

        X = np.hstack([novas, antigas, absolutas]).astype(np.float32)
        nomes = nomes_novas + nomes_antigas + ["abs_x", "abs_y"]
        assert X.shape[1] == len(nomes)

        semente = int(pac["id"][-3:]) * 2 + (v["fase"] == "sistole")
        tr = amostrar_treino(v["y"], AMOSTRAS_POR_VOLUME, semente=semente)
        te = np.random.default_rng(semente).choice(len(X), int(FRACAO_TESTE * len(X)), replace=False)
        saida.append({"paciente": v["paciente"], "fase": v["fase"], "X_tr": X[tr], "y_tr": v["y"][tr],
                      "X_te": X[te], "y_te": v["y"][te], "nomes": nomes})
    return saida


def configuracoes(nomes):
    novas = [n for n in nomes if not n.startswith(("ant ", "abs_"))]
    antigas = [n for n in nomes if n.startswith("ant ")]
    aparencia = [n for n in novas if n not in ("dist", "dx", "dy", "z")]
    radial_antiga = [n for n in antigas if "Radial" in n]

    def sem(*prefixos):
        return [n for n in novas if not n.startswith(prefixos)]

    return {
        "A0 atuais (18)": antigas,
        "A1 atuais sem DoG nem prior": [n for n in antigas if "DoG" not in n and "Prior" not in n],
        "B0 só aparência nova": aparencia,
        "B1 aparência nova + d/R do Hough antigo": aparencia + radial_antiga,
        "B2 aparência nova + distância ao novo centro": aparencia + ["dist"],
        "B3 B2 + dx, dy": aparencia + ["dist", "dx", "dy"],
        "B4 B3 + z (todas as novas)": novas,
        "C1 todas sem intensidade": sem("intensidade"),
        "C2 todas sem gradientes": sem("grad"),
        "C3 todas sem laplacianos": sem("lap"),
        "C4 todas sem desvio padrão local": sem("std"),
        "C5 todas sem hessiana": sem("hess"),
        "C6 todas sem distância": sem("dist"),
        "C7 todas sem dx, dy": sem("dx", "dy"),
        "C8 todas sem escala sigma 8": [n for n in novas if not n.endswith("_s8")],
        "D1 posição absoluta (x, y) em vez da relativa": aparencia + ["z", "abs_x", "abs_y"],
    }


def configuracoes_tipos_escalas(nomes):
    """
    Cada tipo sozinho (intensidade, média local, gradiente, laplaciano) e cada escala sozinha,
    sem e com as características de posição relativa.
    """
    posicao = ["dist", "dx", "dy", "z"]
    escalas = ["s1", "s2", "s4", "s8"]
    tipos = ["gauss", "grad", "lap"]
    grupos = {"intensidade": ["intensidade"]}
    for t, nome in zip(tipos, ("média local", "gradiente", "laplaciano")):
        grupos[f"{nome} (4 escalas)"] = [f"{t}_{e}" for e in escalas]
    for e in escalas:
        grupos[f"3 tipos, só sigma {e[1:]}"] = [f"{t}_{e}" for t in tipos]
    grupos["3 tipos, sigma 1-2"] = [f"{t}_{e}" for t in tipos for e in escalas[:2]]
    grupos["3 tipos, sigma 1-4"] = [f"{t}_{e}" for t in tipos for e in escalas[:3]]
    grupos["intensidade + 3 tipos, sigma 1-8"] = ["intensidade"] + [f"{t}_{e}" for t in tipos for e in escalas]
    assert all(f in nomes for g in grupos.values() for f in g)
    return {**{f"{n} | sem posição": g for n, g in grupos.items()},
            "só posição relativa": posicao,
            **{f"{n} | com posição": g + posicao for n, g in grupos.items()}}


def avaliar(vols, folds, colunas):
    linhas = []
    for treino, teste in folds:
        tr = [v for v in vols if v["paciente"] in treino]
        rf = RandomForestClassifier(n_estimators=60, max_depth=15, n_jobs=-1, random_state=42)
        rf.fit(np.vstack([v["X_tr"][:, colunas] for v in tr]), np.concatenate([v["y_tr"] for v in tr]))
        for v in (v for v in vols if v["paciente"] in teste):
            m = metricas_segmentacao(v["y_te"], rf.predict(v["X_te"][:, colunas]))
            linhas.append({"paciente": v["paciente"], "fase": v["fase"], **m})
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    por_escalas = "--escalas" in sys.argv
    pacientes = descobrir_pacientes()
    folds = obter_folds(pacientes)
    vols = [v for p in Parallel(n_jobs=-1)(delayed(amostras_paciente)(p) for p in pacientes) for v in p]
    nomes = vols[0]["nomes"]
    resumo = []
    escolha = configuracoes_tipos_escalas if por_escalas else configuracoes
    for nome, feats in escolha(nomes).items():
        t0 = time.time()
        t = avaliar(vols, folds, [nomes.index(f) for f in feats])
        fase = t.groupby("fase").DSC_Media.mean()
        resumo.append({"configuracao": nome, "n_caracteristicas": len(feats),
                       **{f"DSC_{e}": t[f"DSC_{e}"].mean() * 100 for e in ("RV", "MYO", "LV", "Media")},
                       "DSC_diastole": fase["diastole"] * 100, "DSC_sistole": fase["sistole"] * 100})
        r = resumo[-1]
        print(f"{nome:48s} n={len(feats):2d} | RV={r['DSC_RV']:.1f} MYO={r['DSC_MYO']:.1f} "
              f"LV={r['DSC_LV']:.1f} | Média={r['DSC_Media']:.1f} (dia {r['DSC_diastole']:.1f}, "
              f"sis {r['DSC_sistole']:.1f}) [{time.time() - t0:.0f} s]", flush=True)
    guardar_csv(pd.DataFrame(resumo).round(2), "tarefa1", "tipos_escalas" if por_escalas else "ablacao")
