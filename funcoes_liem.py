import numpy as np
from sklearn.metrics import recall_score, precision_score, roc_auc_score
from funcoes import calcular_dice_score


def calcular_metricas_completas(y_true, y_pred, y_proba=None):
    """
    Calcula DSC (Dice), Recall, Precision e AUC para RV (1), MYO (2), LV (3) e Média.
    """
    labels = [1, 2, 3]
    nomes = ["RV", "MYO", "LV"]

    dices = calcular_dice_score(y_true, y_pred)
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    precisions = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    metricas = {
        "DSC": dices,
        "Recall": {n: r for n, r in zip(nomes, recalls)},
        "Precision": {n: p for n, p in zip(nomes, precisions)},
    }
    metricas["Recall"]["Media"] = float(np.mean(recalls))
    metricas["Precision"]["Media"] = float(np.mean(precisions))

    if y_proba is not None:
        aucs = {}
        for idx, nome in zip(labels, nomes):
            y_bin = (y_true == idx).astype(int)
            if len(np.unique(y_bin)) == 2:
                aucs[nome] = roc_auc_score(y_bin, y_proba[:, idx])
            else:
                aucs[nome] = np.nan
        aucs["Media"] = float(np.nanmean(list(aucs.values())))
        metricas["AUC"] = aucs

    return metricas
