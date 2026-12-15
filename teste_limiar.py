"""
Ajuste do limiar de decisão do Random Forest (SWT sym4).

Regra normal (argmax): cada píxel fica com a classe mais provável.
Regra com limiar t: um píxel só é marcado como coração se
    P(coração) = 1 - P(fundo) >= t
e, nesse caso, fica com a estrutura cardíaca mais provável (RV, MYO ou LV).
Quanto maior t, mais certeza o modelo precisa para marcar coração.

O limiar é escolhido só com os 2 doentes de treino de cada fold
(treinar num, validar no outro, trocar). O doente de teste nunca entra na escolha.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
    calcular_dice_score,
)
from funcoes_liem import calcular_metricas_completas

SEMENTES = [0, 1, 2]
WAVELET = "sym4"
LIMIARES = np.round(np.arange(0.30, 0.951, 0.05), 2)


def treinar_rf(doentes, semente):
    X = np.vstack([d["X"] for d in doentes])
    y = np.concatenate([d["y"] for d in doentes])
    X, y = balancear_dados_treino(X, y, proporcao_fundo=2.0, random_state=semente)
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=15, n_jobs=-1, random_state=semente
    )
    rf.fit(X, y)
    assert list(rf.classes_) == [0, 1, 2, 3], rf.classes_
    return rf


def aplicar_limiar(proba, t):
    """proba: (n_pixeis, 4), colunas = fundo, RV, MYO, LV."""
    p_coracao = 1.0 - proba[:, 0]
    estrutura = np.argmax(proba[:, 1:], axis=1) + 1
    return np.where(p_coracao >= t, estrutura, 0)


def escolher_limiar(treino, semente):
    """Escolhe t com os 2 doentes de treino; devolve t e a curva Dice(t)."""
    curvas = []
    for a, b in [(0, 1), (1, 0)]:
        rf = treinar_rf([treino[a]], semente)
        proba = rf.predict_proba(treino[b]["X"])
        curvas.append([
            calcular_dice_score(treino[b]["y"], aplicar_limiar(proba, t))["Media"]
            for t in LIMIARES
        ])
    curva = np.mean(curvas, axis=0)
    return LIMIARES[int(np.argmax(curva))], curva


# ----- Dados -----
volumes = []
for n in ["001", "004", "005"]:
    base = f"mini_ACDC/patient{n}/patient{n}_frame01"
    volumes.append({
        "id": f"Patient {n}",
        "mri": normalizar_volume(load(f"{base}.nii.gz")),
        "gt": load(f"{base}_gt.nii.gz"),
    })

dados = []
for v in volumes:
    X, y = extrair_caracteristicas_volume(v["mri"], v["gt"], num_niveis=4, wavelet=WAVELET)
    dados.append({"id": v["id"], "X": X, "y": y})
print(f"Características: {dados[0]['X'].shape[1]} (SWT {WAVELET})")

# ----- Experiência -----
REGRAS = ["Sem ajuste (argmax)", "Com limiar ajustado"]
por_semente = {r: [] for r in REGRAS}          # média dos 3 folds, por semente
por_doente = {r: {d["id"]: [] for d in dados} for r in REGRAS}
limiares_escolhidos = {d["id"]: [] for d in dados}
curvas_validacao = {}                            # para a figura (semente 0)

for semente in SEMENTES:
    folds = {r: [] for r in REGRAS}
    for i, teste in enumerate(dados):
        treino = [d for j, d in enumerate(dados) if j != i]

        t, curva = escolher_limiar(treino, semente)
        limiares_escolhidos[teste["id"]].append(t)
        if semente == SEMENTES[0]:
            curvas_validacao[teste["id"]] = (curva, t)

        rf = treinar_rf(treino, semente)
        proba = rf.predict_proba(teste["X"])
                # Só para análise: Dice no doente de teste para cada limiar (NÃO entra na escolha)
        curva_teste = [calcular_dice_score(teste["y"], aplicar_limiar(proba, tt))["Media"]
                       for tt in LIMIARES]
        k = int(np.argmax(curva_teste))
        print(f"    [diagnóstico] melhor t no teste = {LIMIARES[k]:.2f}, Dice {curva_teste[k]*100:.1f}")
        previsoes = {
            REGRAS[0]: np.argmax(proba, axis=1),
            REGRAS[1]: aplicar_limiar(proba, t),
        }

        linha = f"  semente {semente}, {teste['id']} (t = {t:.2f}):"
        for regra, prev in previsoes.items():
            m = calcular_metricas_completas(teste["y"], prev, proba)
            folds[regra].append([
                m["DSC"]["RV"], m["DSC"]["MYO"], m["DSC"]["LV"], m["DSC"]["Media"],
                m["Recall"]["Media"], m["Precision"]["Media"], m["AUC"]["Media"],
            ])
            por_doente[regra][teste["id"]].append(m["DSC"]["Media"])
            linha += f"  {regra}: Dice {m['DSC']['Media']*100:.1f}"
        print(linha)

    for regra in REGRAS:
        por_semente[regra].append(np.mean(folds[regra], axis=0))

# ----- Resultados -----
print("\n===== RESUMO (média de 3 folds e 3 sementes) =====")
print(f"{'Regra':<22} {'RV':>6} {'MYO':>6} {'LV':>6} {'Dice média ± desvio':>20} "
      f"{'Recall':>7} {'Prec':>6} {'AUC':>7}")
for regra in REGRAS:
    v = np.array(por_semente[regra])
    r = v.mean(axis=0)
    rv, myo, lv, dsc, rec, prec = r[:6] * 100
    print(f"{regra:<22} {rv:>6.1f} {myo:>6.1f} {lv:>6.1f} "
          f"{dsc:>13.2f} ± {v[:, 3].std()*100:<4.2f} {rec:>7.1f} {prec:>6.1f} {r[6]:>7.4f}")

print("\n===== DICE MÉDIO POR DOENTE (%) =====")
print(f"{'Regra':<22}" + "".join(f"{d['id']:>14}" for d in dados))
for regra in REGRAS:
    print(f"{regra:<22}" + "".join(
        f"{np.mean(por_doente[regra][d['id']])*100:>14.1f}" for d in dados))

print("\n===== LIMIAR ESCOLHIDO POR FOLD (sementes 0, 1, 2) =====")
for d in dados:
    print(f"  teste {d['id']}: {limiares_escolhidos[d['id']]}")

# Curvas Dice(t) na validação interna (só doentes de treino), semente 0
plt.figure(figsize=(8, 5))
for nome, (curva, t) in curvas_validacao.items():
    linha, = plt.plot(LIMIARES, np.array(curva) * 100, marker="o", label=f"Fold com teste {nome}")
    plt.axvline(t, color=linha.get_color(), linestyle="--", alpha=0.6)
plt.xlabel("Limiar t  (P(coração) mínima para marcar coração)")
plt.ylabel("Dice médio na validação interna (%)")
plt.title(f"Escolha do limiar com os doentes de treino (RF, SWT {WAVELET}, semente 0)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("limiar_validacao.png", dpi=150)
print("\nFigura guardada em: limiar_validacao.png")