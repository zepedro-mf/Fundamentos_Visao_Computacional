"""
Tarefa IV - Campo aleatório de Markov (MRF) numa fatia e minimização por cortes em grafos.

Energia de uma segmentação x:
    E(x) = soma_p D_p(x_p) + lambda * soma_{p,q vizinhos} w_pq * V(x_p, x_q)
    D_p(c)   termo de dados: -log da probabilidade do classificador, já com o limiar ajustado
    w_pq     contraste: perto de 1 em zonas lisas, perto de 0 sobre um contorno da imagem
    V(a, b)  custo de duas classes serem vizinhas (0 se forem iguais)
Com lambda = 0, o mínimo é a decisão píxel a píxel das tarefas anteriores.

Com quatro classes o mínimo exato não se obtém com um só corte. Usa-se alpha-expansion
(Boykov, Veksler e Zabih, 2001): para cada classe alfa, um corte mínimo decide de uma vez que
píxeis mudam para alfa. Cada corte é exato e a energia nunca sobe.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

try:
    import maxflow   # PyMaxflow (opcional): o mesmo corte, mais rápido
except ImportError:
    maxflow = None

FUNDO, RV, MYO, LV = range(4)

# Potts: qualquer par de classes diferentes custa 1
V_POTTS = 1.0 - np.eye(4)
# Anatómico: o miocárdio envolve o LV, por isso LV-fundo e LV-RV custam o dobro. Continua a ser
# uma métrica (2 <= 1 + 1 passando pelo MYO), condição exigida pelo alpha-expansion
V_ANATOMICO = V_POTTS.copy()
for _a, _b in ((LV, FUNDO), (LV, RV)):
    V_ANATOMICO[_a, _b] = V_ANATOMICO[_b, _a] = 2.0


def termo_dados(proba, limiares):
    """-log da probabilidade depois de aplicados os pesos do limiar: (n, 4)."""
    p = proba * np.asarray(limiares, dtype=np.float32)
    return -np.log(np.clip(p / p.sum(axis=1, keepdims=True), 1e-4, 1)).astype(np.float64)


def vizinhancas(fatia, usar_contraste=True):
    """
    Pares de píxeis da vizinhança-8 e respetivos pesos w_pq = exp(-(Ip-Iq)^2 / (2 beta)) / dist,
    com beta = média de (Ip-Iq)^2 na fatia. Sem contraste, w_pq = 1 / dist.
    """
    H, W = fatia.shape
    idx = np.arange(H * W).reshape(H, W)
    f = fatia.astype(np.float64)
    pares = [(idx[:, :-1], idx[:, 1:], 1.0), (idx[:-1, :], idx[1:, :], 1.0),
             (idx[:-1, :-1], idx[1:, 1:], np.sqrt(2)), (idx[:-1, 1:], idx[1:, :-1], np.sqrt(2))]
    p = np.concatenate([a.ravel() for a, _, _ in pares])
    q = np.concatenate([b.ravel() for _, b, _ in pares])
    w = np.concatenate([np.full(a.size, 1 / d) for a, _, d in pares])
    if usar_contraste:
        d2 = (f.ravel()[p] - f.ravel()[q]) ** 2
        w = w * np.exp(-d2 / (2 * max(d2.mean(), 1e-6)))
    return p, q, w


def energia(x, D, p, q, w, V, lam):
    return D[np.arange(len(x)), x].sum() + lam * (w * V[x[p], x[q]]).sum()


def _corte_minimo(custo0, custo1, p, q, cap):
    """
    Minimiza soma_p custo_p(z_p) + soma cap_pq [z_p = 0 e z_q = 1], com z binário.
    Devolve z (bool). Usa o PyMaxflow se existir; senão, o fluxo máximo do scipy.
    """
    n = len(custo0)
    minimo = np.minimum(custo0, custo1)
    c0, c1 = custo0 - minimo, custo1 - minimo
    if maxflow is not None:
        g = maxflow.Graph[float](n, len(p))
        nos = g.add_grid_nodes(n)
        g.add_edges(p, q, cap, np.zeros_like(cap))
        g.add_grid_tedges(nos, c1, c0)   # z = 1 é o lado do poço: corta a aresta da fonte
        g.maxflow()
        return g.get_grid_segments(nos)

    # scipy só aceita capacidades inteiras: escala de 1e4
    s, t, k = n, n + 1, np.arange(n)
    linhas = np.concatenate([p, np.full(n, s), k])
    colunas = np.concatenate([q, k, np.full(n, t)])
    valores = np.round(np.concatenate([cap, c1, c0]) * 1e4).astype(np.int32)
    G = coo_matrix((valores, (linhas, colunas)), shape=(n + 2, n + 2)).tocsr()
    residual = G - maximum_flow(G, s, t).flow
    residual.data[residual.data < 0] = 0
    residual.eliminate_zeros()
    fonte = np.zeros(n + 2, dtype=bool)
    fonte[breadth_first_order(residual, s, return_predecessors=False)] = True
    return ~fonte[:n]


def expandir(x, alfa, D, p, q, w, V, lam):
    """Melhor movimento de expansão: cada píxel mantém a classe (z = 0) ou passa a alfa (z = 1)."""
    k = np.arange(len(x))
    custo0, custo1 = D[k, x].copy(), D[k, alfa].copy()
    # E(0,0)=A, E(0,1)=B, E(1,0)=C, E(1,1)=0. Decomposição de Kolmogorov e Zabih (2004):
    # C*z_p + (-C)*z_q [+ A constante transferida] + (B + C - A) * [z_p = 0 e z_q = 1]
    A = lam * w * V[x[p], x[q]]
    B = lam * w * V[x[p], alfa]
    C = lam * w * V[alfa, x[q]]
    n = len(x)
    custo1 += np.bincount(p, C - A, n)
    custo1 += np.bincount(q, -C, n)
    z = _corte_minimo(custo0, custo1, p, q, np.maximum(B + C - A, 0))
    return np.where(z, alfa, x)


def alpha_expansion(D, p, q, w, V, lam, max_ciclos=5):
    """Repete as expansões das quatro classes até a energia deixar de descer."""
    x = D.argmin(axis=1)
    if lam == 0:
        return x
    melhor = energia(x, D, p, q, w, V, lam)
    for _ in range(max_ciclos):
        antes = melhor
        for alfa in range(4):
            novo = expandir(x, alfa, D, p, q, w, V, lam)
            e = energia(novo, D, p, q, w, V, lam)
            if e < melhor - 1e-9:
                x, melhor = novo, e
        if melhor >= antes - 1e-9:
            break
    return x
