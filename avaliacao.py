"""
Base comum de avaliação das tarefas I a IV: mesmos dados, mesmos folds e mesmas métricas,
para os resultados serem comparáveis entre tarefas.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from file_io import load
from funcoes import localizar_coracao, normalizar_volume_percentis

RAIZ = Path(__file__).resolve().parent
PASTA_DADOS = RAIZ / "reduced_set"
PASTA_RESULTADOS = RAIZ / "resultados"
ESTRUTURAS = {"RV": 1, "MYO": 2, "LV": 3}
METRICAS = ["DSC", "Recall", "Precision", "AUC"]


# ------------------------------------------------------------------------------------
# Dados
# ------------------------------------------------------------------------------------

def descobrir_pacientes(max_pacientes=None):
    """
    Pacientes com ground truth (40 dos 50 do reduced_set), cada um com os caminhos das duas
    fases. As máscaras dos pacientes 041 a 050 não foram fornecidas.
    """
    pacientes = []
    for pasta in sorted(PASTA_DADOS.glob("patient*")):
        gts = sorted(pasta.glob("*_gt.nii.gz"))
        if len(gts) != 2:
            continue
        pacientes.append({
            "id": pasta.name,
            "gt": [str(g) for g in gts],
            "mri": [str(g).replace("_gt.nii.gz", ".nii.gz") for g in gts],
        })
    return pacientes[:max_pacientes]


def carregar_paciente(pac):
    """
    Carrega as duas fases de um paciente, normaliza-as e localiza o coração.
    Devolve uma lista com 2 volumes (diástole, sístole).
    """
    mris = [load(c, header=True) for c in pac["mri"]]
    # O affine do ACDC é a identidade: o tamanho real do píxel está no cabeçalho
    espacamento = float(mris[0][2].get_zooms()[0])
    brutos = [m[0] for m in mris]
    normas = [normalizar_volume_percentis(b) for b in brutos]
    centro = localizar_coracao(normas[0], normas[1], espacamento)

    volumes = []
    for i, fase in enumerate(("diastole", "sistole")):
        gt = np.rint(load(pac["gt"][i])).astype(np.uint8)
        volumes.append({
            "paciente": pac["id"], "fase": fase, "id": f"{pac['id']}_{fase}",
            "bruto": brutos[i], "mri": normas[i], "gt": gt,
            "y": np.moveaxis(gt, -1, 0).ravel(),
            "shape": gt.shape, "centro": centro, "espacamento": espacamento,
        })
    return volumes


def obter_folds(pacientes, n_folds=5, semente=42):
    """
    Lista de (ids_treino, ids_teste). A divisão é por paciente: as duas fases e todas as
    fatias do mesmo paciente ficam sempre do mesmo lado.
    """
    ids = np.array([p["id"] for p in pacientes])
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=semente)
    return [(set(ids[tr]), set(ids[te])) for tr, te in kf.split(ids)]


def amostrar_treino(y, n_amostras, proporcao_fundo=2.0, semente=42):
    """
    Índices de treino de um volume: 1 parte de coração para proporcao_fundo de fundo.
    Cada volume contribui com o mesmo número de píxeis, para todos os pacientes pesarem igual.
    """
    rng = np.random.default_rng(semente)
    coracao, fundo = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
    n_c = min(len(coracao), int(n_amostras / (1 + proporcao_fundo)))
    n_f = min(len(fundo), int(n_c * proporcao_fundo))
    return np.concatenate([rng.choice(coracao, n_c, replace=False),
                           rng.choice(fundo, n_f, replace=False)])


def para_volume(vetor, shape):
    """Vetor de píxeis (ordenado fatia a fatia) -> volume (H, W, S)."""
    H, W, S = shape
    return np.moveaxis(vetor.reshape((S, H, W)), 0, -1)


# ------------------------------------------------------------------------------------
# Limiar de decisão
# ------------------------------------------------------------------------------------

def decidir(proba, pesos=(1, 1, 1, 1)):
    """
    Classe com maior pesos[c] * P(c). Com pesos iguais é o argmax habitual. Baixar o peso de
    uma estrutura sobe o limiar para a aceitar: contra o fundo, exige P(c)/P(fundo) > 1/peso.
    """
    return (proba * np.asarray(pesos, dtype=np.float32)).argmax(axis=1).astype(np.uint8)


def _dsc_medio(amostras, pesos):
    """DSC médio (estruturas e volumes) numa lista de (y, proba)."""
    valores = []
    for y, proba in amostras:
        conta = np.bincount(4 * y.astype(int) + decidir(proba, pesos), minlength=16).reshape(4, 4)
        soma = conta.sum(axis=0) + conta.sum(axis=1)
        valores.append((2 * np.diag(conta)[1:] / np.maximum(soma[1:], 1)).mean())
    return float(np.mean(valores))


def escolher_pesos(amostras, por_estrutura=True, grelha=np.geomspace(0.03, 1.5, 18)):
    """
    Escolhe os pesos que maximizam o DSC médio em amostras = [(y, proba), ...].
    Usar SÓ previsões OOF de pacientes de treino, nunca os de teste.
    por_estrutura=False: um peso comum às três estruturas (um só limiar coração/fundo).
    por_estrutura=True: a seguir ajusta um peso de cada vez, até deixar de melhorar.
    """
    _, w = max((_dsc_medio(amostras, (1, g, g, g)), g) for g in grelha)
    pesos = [1.0, w, w, w]
    if por_estrutura:
        melhor = _dsc_medio(amostras, pesos)
        for _ in range(4):
            antes = melhor
            for c in (1, 2, 3):
                for g in grelha:
                    teste = pesos.copy()
                    teste[c] = g
                    v = _dsc_medio(amostras, teste)
                    if v > melhor:
                        melhor, pesos = v, teste
            if melhor - antes < 1e-4:
                break
    return tuple(float(p) for p in pesos)


# ------------------------------------------------------------------------------------
# Métricas
# ------------------------------------------------------------------------------------

def metricas_segmentacao(gt, pred, proba=None):
    """
    DSC, Recall, Precision e AUC (um contra todos) por estrutura, e a média das três.
    proba: matriz (n_pixeis, 4) na mesma ordem de gt.ravel() e pred.ravel().
    Convenções: estrutura ausente do GT -> Recall e AUC são NaN; estrutura presente mas não
    prevista -> DSC, Recall e Precision são 0; ausente do GT e da previsão -> tudo NaN.
    """
    gt, pred = gt.ravel(), pred.ravel()
    linha = {}
    for nome, c in ESTRUTURAS.items():
        real, prev = gt == c, pred == c
        tp, n_real, n_prev = np.sum(real & prev), real.sum(), prev.sum()
        linha[f"DSC_{nome}"] = 2 * tp / (n_real + n_prev) if n_real + n_prev else np.nan
        linha[f"Recall_{nome}"] = tp / n_real if n_real else np.nan
        linha[f"Precision_{nome}"] = tp / n_prev if n_prev else (0.0 if n_real else np.nan)
        if proba is not None:
            linha[f"AUC_{nome}"] = roc_auc_score(real, proba[:, c]) if n_real else np.nan
    for m in METRICAS:
        valores = [linha[f"{m}_{n}"] for n in ESTRUTURAS if f"{m}_{n}" in linha]
        if valores:
            linha[f"{m}_Media"] = np.nan if np.all(np.isnan(valores)) else np.nanmean(valores)
    return linha


def avaliar_volume(vol, proba, pred_vol):
    """
    Devolve (linha do volume, linhas por fatia). proba tem os píxeis fatia a fatia;
    pred_vol é a segmentação final (H, W, S), já com pós-processamento.
    """
    info = {"id": vol["id"], "paciente": vol["paciente"], "fase": vol["fase"]}
    pred = np.moveaxis(pred_vol, -1, 0).ravel()
    linha = {**info, **metricas_segmentacao(vol["y"], pred, proba)}
    fatias = [{**info, "fatia": z, **metricas_segmentacao(vol["gt"][:, :, z], pred_vol[:, :, z])}
              for z in range(vol["shape"][2])]
    return linha, fatias


def resumir(tabela):
    """Média ± desvio padrão entre volumes (em %), por fase e no total."""
    linhas = []
    for fase, t in [("diastole", tabela[tabela.fase == "diastole"]),
                    ("sistole", tabela[tabela.fase == "sistole"]), ("ambas", tabela)]:
        for est in [*ESTRUTURAS, "Media"]:
            linha = {"fase": fase, "estrutura": est, "n": len(t)}
            for m in METRICAS:
                if f"{m}_{est}" in t:
                    linha[m] = 100 * t[f"{m}_{est}"].mean()
                    linha[f"{m}_dp"] = 100 * t[f"{m}_{est}"].std()
            linhas.append(linha)
    return pd.DataFrame(linhas).round(1)


def guardar_csv(tabela, tarefa, nome, casas=4):
    pasta = PASTA_RESULTADOS / tarefa
    pasta.mkdir(parents=True, exist_ok=True)
    caminho = pasta / f"{nome}.csv"
    pd.DataFrame(tabela).round(casas).to_csv(caminho, index=False)
    print(f"Guardado: {caminho.relative_to(RAIZ)}")
