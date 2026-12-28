"""
Tarefa I - Erro de localização do coração: Hough original vs. movimento + Hough.
O ground truth só é usado aqui para medir o erro, nunca para localizar.
Saída: resultados/tarefa1/localizacao.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from avaliacao import carregar_paciente, descobrir_pacientes, guardar_csv
from funcoes import centro_movimento, detetar_circulo_hough_volume, normalizar_volume


def erros_paciente(pac):
    vols = carregar_paciente(pac)
    esp = vols[0]["espacamento"]
    gt = np.concatenate([v["gt"] for v in vols], axis=2)
    lv = np.argwhere(gt == 3)[:, :2].mean(axis=0)

    def erro(cy, cx):
        return float(np.hypot(cy - lv[0], cx - lv[1]) * esp)

    linha = {"paciente": pac["id"]}
    for v in vols:
        cx, cy, _ = detetar_circulo_hough_volume(normalizar_volume(v["bruto"]))
        linha[f"hough_{v['fase']}"] = erro(cy, cx)
    linha["movimento"] = erro(*centro_movimento(vols[0]["mri"], vols[1]["mri"], esp))
    linha["movimento_hough"] = erro(*vols[0]["centro"][:2])
    return linha


if __name__ == "__main__":
    tabela = pd.DataFrame(Parallel(n_jobs=-1)(delayed(erros_paciente)(p) for p in descobrir_pacientes()))
    guardar_csv(tabela, "tarefa1", "localizacao")
    print("Distância do centro estimado ao centro real do LV (mm):")
    for metodo in tabela.columns[1:]:
        e = tabela[metodo]
        print(f"  {metodo:16s} mediana={e.median():6.1f}  máximo={e.max():6.1f}  "
              f"falhas (>30 mm)={int((e > 30).sum())}/{len(e)}")
