"""Testes do mrf.py em grelhas pequenas, onde se podem experimentar todas as segmentações."""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do projeto

import numpy as np

from tarefa4 import mrf


def testar(repeticoes=60):
    rng = np.random.default_rng(0)
    otimos, razoes = 0, []
    for r in range(repeticoes):
        H, W = 2, 4
        D = -np.log(rng.dirichlet(np.ones(4) * 0.7, H * W).clip(1e-4))
        p, q, w = mrf.vizinhancas(rng.normal(size=(H, W)))
        V, lam = (mrf.V_POTTS, mrf.V_ANATOMICO)[r % 2], rng.uniform(0.1, 2)

        def E(x):
            return mrf.energia(np.asarray(x), D, p, q, w, V, lam)

        # 1. Cada expansão tem de ser o melhor movimento possível
        x0 = rng.integers(0, 4, H * W)
        for alfa in range(4):
            melhor = min(E(np.where(z, alfa, x0)) for z in itertools.product([False, True], repeat=H * W))
            assert abs(E(mrf.expandir(x0, alfa, D, p, q, w, V, lam)) - melhor) < 2e-3
        # 2. Energia final face ao mínimo global (o alpha-expansion garante só um limite)
        minimo = min(E(x) for x in itertools.product(range(4), repeat=H * W)) if r < 6 else None
        final = E(mrf.alpha_expansion(D, p, q, w, V, lam))
        assert final <= E(D.argmin(axis=1)) + 1e-9
        if minimo is not None:
            razoes.append(final / minimo)
            otimos += final - minimo < 2e-3
    print(f"  expansões ótimas em {repeticoes} casos; mínimo global em {otimos}/6 (pior razão {max(razoes):.3f})")


if __name__ == "__main__":
    if mrf.maxflow is not None:
        print("PyMaxflow:")
        testar()
    mrf.maxflow = None
    print("scipy:")
    testar()
