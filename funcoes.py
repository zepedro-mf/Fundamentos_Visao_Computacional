from file_io import load
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
import pywt
import cv2
from skimage.transform import hough_circle, hough_circle_peaks
from skimage.feature import hessian_matrix, hessian_matrix_eigvals

def extrair_slices(caminho):
    mri_volume = load(caminho)
    num_fatias = mri_volume.shape[2]
    
    lista_fatias = []
    for i in range(num_fatias):
        fatia = mri_volume[:, :, i]
        fatia_rodada = np.rot90(fatia, -1)
        lista_fatias.append(fatia_rodada)
        
    return lista_fatias

# --------------------------------------------------------------------------------

def normalizar_volume(volume):
    v_min = volume.min()
    v_max = volume.max()
    
    if v_max == v_min:
        return np.zeros_like(volume, dtype=np.float32)
        
    volume_normalizado = ((volume - v_min) / (v_max - v_min)) * 255.0
    
    return volume_normalizado

# --------------------------------------------------------------------------------

def extrair_intensidades_por_regiao(mri_norm, gt):
    """
    Agrupa os píxeis do MRI de acordo com as regiões anatómicas da máscara.
    Devolve um dicionário onde cada chave é o nome da região.
    """
    regioes = {
        "RV": mri_norm[gt == 1],             # Ventrículo Direito
        "MYO": mri_norm[gt == 2],            # Miocárdio
        "LV": mri_norm[gt == 3],             # Ventrículo Esquerdo
        "Coracao_Total": mri_norm[gt > 0],   # Todo o coração reunido
        "Fundo": mri_norm[gt == 0]           # Ar e outros tecidos
    }
    
    return regioes

# ------------------------------------------------------------------------------------------------------------

def extrair_caracteristicas_completas(fatia, sigma_fixo=1.0, num_niveis=3, wavelet='haar',
                                      prior_hough=None, dist_radial_hough=None,
                                      usar_local_std=False, usar_dog=False, usar_hessiana=False):
    """
    Extrai o espaço de características multiescala pixel a pixel sem decimação:
    1. Intensidade original (1 feature)
    2. Pirâmide Gaussiana iterativa (Gaussian, Gradiente, Laplaciano [+ DoG se ativo])
    3. Desvio Padrão Local 5x5 (se usar_local_std=True)
    4. Autovalores da Matriz Hessiana (se usar_hessiana=True)
    5. Wavelet Estacionária SWT (se wavelet != None)
    6. Prior geométrico Canny + Hough e/ou Distância Radial d/R (se fornecidos)
    """
    features = []

    features.append(fatia.ravel())

    # Cada iteração reutiliza o resultado anterior: I_k = I_{k-1} * G(sigma_fixo)
    img_filtrada = fatia.copy()

    for nivel in range(num_niveis):
        img_anterior = img_filtrada
        img_filtrada = ndimage.gaussian_filter(img_filtrada, sigma=sigma_fixo)
        features.append(img_filtrada.ravel())

        # Gradiente de Sobel: Magnitude (sem orientação cos/sin)
        gx = ndimage.sobel(img_filtrada, axis=0)
        gy = ndimage.sobel(img_filtrada, axis=1)
        gradiente = np.hypot(gx, gy)
        features.append(gradiente.ravel())

        # Laplaciano do nível atual
        laplaciano = ndimage.laplace(img_filtrada)
        features.append(laplaciano.ravel())

        # Diferença de Gaussianas (DoG) entre escalas consecutivas
        if usar_dog:
            dog = img_anterior - img_filtrada
            features.append(dog.ravel())

    # Desvio Padrão Local (janela 5x5)
    if usar_local_std:
        f_float = fatia.astype(np.float32)
        media_local = ndimage.uniform_filter(f_float, size=5)
        media_quad = ndimage.uniform_filter(f_float ** 2, size=5)
        local_std = np.sqrt(np.maximum(0.0, media_quad - media_local ** 2))
        features.append(local_std.ravel())

    # Autovalores da Matriz Hessiana (distingue cavidades/blobs de paredes/ridges)
    if usar_hessiana:
        H_elems = hessian_matrix(fatia.astype(np.float32), sigma=sigma_fixo, order='rc', use_gaussian_derivatives=False)
        lambda1, lambda2 = hessian_matrix_eigvals(H_elems)
        features.append(lambda1.ravel())
        features.append(lambda2.ravel())

    # Wavelet Estacionária (SWT) - Nível 1 sem decimação
    if wavelet is not None:
        coefs = pywt.swt2(fatia, wavelet, level=1)
        cA, (cH, cV, cD) = coefs[0]

        features.append(cA.ravel())
        features.append(cH.ravel())
        features.append(cV.ravel())
        features.append(cD.ravel())

    # Prior geométrico Canny + Hough Circular (se fornecido)
    if prior_hough is not None:
        features.append(prior_hough.ravel())

    # Distância radial normalizada ao centro de Hough: d / R (se fornecida)
    if dist_radial_hough is not None:
        features.append(dist_radial_hough.ravel())

    X = np.column_stack(features)
    return X


def gerar_nomes_caracteristicas(num_niveis, wavelet=None, usar_canny_hough=False,
                                usar_dist_radial=False, usar_local_std=False,
                                usar_dog=False, usar_hessiana=False):
    """Gera automaticamente a lista de legendas consoante as features ativas."""
    nomes = ["1. Intensidade Original"]
    idx = 2

    for nivel in range(1, num_niveis + 1):
        nomes.append(f"{idx}. Gaussiana Nível {nivel}")
        nomes.append(f"{idx+1}. Gradiente Nível {nivel}")
        nomes.append(f"{idx+2}. Laplaciano Nível {nivel}")
        idx += 3
        if usar_dog:
            nomes.append(f"{idx}. DoG Nível {nivel}")
            idx += 1

    if usar_local_std:
        nomes.append(f"{idx}. Desvio Padrão Local (5x5)")
        idx += 1

    if usar_hessiana:
        nomes.append(f"{idx}. Hessiana λ1")
        nomes.append(f"{idx+1}. Hessiana λ2")
        idx += 2

    if wavelet is not None:
        nomes.extend([
            f"{idx}. SWT cA (Aprox)",
            f"{idx+1}. SWT cH (Horiz)",
            f"{idx+2}. SWT cV (Vert)",
            f"{idx+3}. SWT cD (Diag)"
        ])
        idx += 4

    if usar_canny_hough:
        nomes.append(f"{idx}. Prior Canny+Hough")
        idx += 1

    if usar_dist_radial:
        nomes.append(f"{idx}. Distância Radial d/R (Hough)")

    return nomes


#-------------------------------------------------------------------------------------------------------------

def extrair_caracteristicas_volume(mri_norm, gt=None, sigma_fixo=1.0, num_niveis=3,
                                   wavelet='haar', usar_canny_hough=False, fator_largura_hough=2.0,
                                   usar_dist_radial=False, usar_local_std=False,
                                   usar_dog=False, usar_hessiana=False):
    """
    Percorre todas as fatias 2D do volume 3D, extrai o espaço de características
    completo de cada fatia e empilha tudo numa matriz global X e vetor y.
    """
    H, W, num_fatias = mri_norm.shape
    prior_hough = None
    dist_radial_hough = None
    if usar_canny_hough or usar_dist_radial:
        cx, cy, raio = detetar_circulo_hough_volume(mri_norm)
        if usar_canny_hough:
            prior_hough = gerar_mapa_prior_hough((H, W), cx, cy, raio, fator_largura=fator_largura_hough)
        if usar_dist_radial:
            dist_radial_hough = gerar_mapa_distancia_radial_hough((H, W), cx, cy, raio)

    lista_X = []
    lista_y = []
    
    for i in range(num_fatias):
        fatia_mri = mri_norm[:, :, i]
        
        X_fatia = extrair_caracteristicas_completas(
            fatia_mri,
            sigma_fixo=sigma_fixo,
            num_niveis=num_niveis,
            wavelet=wavelet,
            prior_hough=prior_hough,
            dist_radial_hough=dist_radial_hough,
            usar_local_std=usar_local_std,
            usar_dog=usar_dog,
            usar_hessiana=usar_hessiana,
        )
        lista_X.append(X_fatia)
        
        if gt is not None:
            fatia_gt = gt[:, :, i]
            lista_y.append(fatia_gt.ravel())
            
    X_volume = np.vstack(lista_X)
    
    if gt is not None:
        y_volume = np.concatenate(lista_y)
        return X_volume, y_volume
        
    return X_volume

#--------------------------------------------------------------

def balancear_dados_treino(X, y, proporcao_fundo=2.0, random_state=42):
    """
    Mantém todos os píxeis de coração (y > 0) e subamostra aleatoriamente o fundo (y == 0).
    proporcao_fundo: quantas vezes mais amostras de fundo queremos em relação ao coração.
    """
    np.random.seed(random_state)
    
    # Índices dos píxeis de coração vs fundo
    idx_coracao = np.where(y > 0)[0]
    idx_fundo   = np.where(y == 0)[0]
    
    n_coracao = len(idx_coracao)
    n_fundo_desejado = int(n_coracao * proporcao_fundo)
    
    # Sortear aleatoriamente os índices de fundo
    idx_fundo_amostrado = np.random.choice(idx_fundo, size=n_fundo_desejado, replace=False)
    
    # Juntar os índices selecionados e baralhar
    idx_finais = np.concatenate([idx_coracao, idx_fundo_amostrado])
    np.random.shuffle(idx_finais)
    
    return X[idx_finais], y[idx_finais]

#------------------------------------------------------------

def calcular_dice_score(y_true, y_pred):
    """
    Calcula o Coeficiente de Similaridade de Dice (DSC) para as estruturas cardíacas:
    - RV (Ventrículo Direito, label 1)
    - MYO (Miocárdio, label 2)
    - LV (Ventrículo Esquerdo, label 3)
    Retorna um dicionário com os scores de cada classe e a média.
    """
    labels = {
        "RV": 1,
        "MYO": 2,
        "LV": 3
    }
    
    dice_scores = {}
    
    for nome, label in labels.items():
        # Máscaras booleanas para a classe atual
        mask_true = (y_true == label)
        mask_pred = (y_pred == label)
        
        intersecao = np.logical_and(mask_true, mask_pred).sum()
        soma_total = mask_true.sum() + mask_pred.sum()
        
        # Evitar divisão por zero caso a estrutura não exista na imagem
        if soma_total == 0:
            dice = 1.0 if intersecao == 0 else 0.0
        else:
            dice = (2.0 * intersecao) / soma_total
            
        dice_scores[nome] = dice
        
    dice_scores["Media"] = np.mean([dice_scores["RV"], dice_scores["MYO"], dice_scores["LV"]])
    
    return dice_scores

#------------------------------------------------------------

def visualizar_todas_caracteristicas(X, shape_2d, nomes=None, n_cols=4):
    """
    Desenha todas as características presentes em X numa grelha dinâmica
    com espaçamento vertical adequado para evitar sobreposição de títulos.
    - X: matriz (N_pixels, N_features)
    - shape_2d: tuplo com a altura e largura original (H, W)
    - nomes: lista opcional de títulos para cada característica
    - n_cols: quantas colunas de gráficos por linha
    """
    n_features = X.shape[1]
    H, W = shape_2d
    
    n_rows = int(np.ceil(n_features / n_cols))
    
    # Altura generosa por linha (4.0) para dar espaço ao título e imagem
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.8 * n_cols, 3.8 * n_rows))
    axes = np.array(axes).flatten()
    
    for i in range(n_features):
        img_caracteristica = X[:, i].reshape((H, W))
        axes[i].imshow(img_caracteristica, cmap="gray")
        
        if nomes is not None and i < len(nomes):
            axes[i].set_title(nomes[i], fontsize=10, pad=6)
        else:
            axes[i].set_title(f"Feature {i + 1}", fontsize=10, pad=6)
            
        axes[i].axis("off")
        
    for j in range(n_features, len(axes)):
        axes[j].axis("off")
        
    plt.suptitle(f"Espaço de Características ({n_features} Features Extraídas)", fontsize=15, y=0.98)
    # hspace dá espaço vertical entre linhas para os títulos não colidirem
    fig.subplots_adjust(top=0.92, bottom=0.03, left=0.04, right=0.96, hspace=0.35, wspace=0.15)
    plt.show()

#---------------------------------------------------------------

def extrair_indices_fronteira(gt_volume):
    """
    Percorre o volume Ground Truth fatia a fatia e deteta os píxeis 
    que estão localizados nas fronteiras das estruturas cardíacas (gt > 0)
    usando Morfologia, sem incluir píxeis de fundo (gt == 0).
    Devolve um array 1D com os índices desses píxeis no volume aplanado.
    """
    num_fatias = gt_volume.shape[2]
    mascara_fronteiras = np.zeros_like(gt_volume, dtype=bool)
    
    estrutura = ndimage.generate_binary_structure(2, 1)
    
    for i in range(num_fatias):
        fatia_gt = gt_volume[:, :, i]
        
        dilatada = ndimage.grey_dilation(fatia_gt, footprint=estrutura)
        erodida  = ndimage.grey_erosion(fatia_gt, footprint=estrutura)
        
        fronteira_fatia = (dilatada != erodida) & (fatia_gt > 0)
        mascara_fronteiras[:, :, i] = fronteira_fatia
        
    indices_fronteira = np.where(mascara_fronteiras.ravel())[0]
    return indices_fronteira

#---------------------------------------------------------------------

def balancear_com_realimentacao(X_treino, y_treino, rf_inicial, indices_fronteira, proporcao_fundo=2.0, max_fracao_erros=0.4, random_state=42):
    """
    Constrói um conjunto de treino reforçado de forma equilibrada:
    1. Mantém 100% dos píxeis de coração (y > 0)
    2. Adiciona píxeis de fronteira entre estruturas
    3. Adiciona uma fração controlada de erros graves (falsos positivos) para não afogar o modelo
    4. Completa com fundo regular até perfazer a proporção desejada de fundo
    """
    np.random.seed(random_state)
    
    # 1. Previsões do modelo inicial nos dados de treino
    y_pred_treino = rf_inicial.predict(X_treino)
    
    # 2. Píxeis de coração (classes 1, 2 e 3)
    idx_coracao = np.where(y_treino > 0)[0]
    n_coracao = len(idx_coracao)
    
    # 3. Falsos positivos (onde era fundo 0 mas o RF previu coração > 0)
    idx_falsos_positivos = np.where((y_treino == 0) & (y_pred_treino > 0))[0]
    
    # Subamostragem inteligente dos erros: limitar a uma percentagem do coração (ex: 40%)
    n_max_erros = int(n_coracao * max_fracao_erros)
    if len(idx_falsos_positivos) > n_max_erros:
        idx_erros_selecionados = np.random.choice(idx_falsos_positivos, size=n_max_erros, replace=False)
    else:
        idx_erros_selecionados = idx_falsos_positivos
        
    # 4. Amostras de fronteira (também limitadas se forem excessivas)
    n_max_front = int(n_coracao * 0.4)
    if len(indices_fronteira) > n_max_front:
        idx_front_selecionados = np.random.choice(indices_fronteira, size=n_max_front, replace=False)
    else:
        idx_front_selecionados = indices_fronteira
        
    # Juntar os índices críticos (sem duplicados)
    idx_criticos = np.unique(np.concatenate([idx_coracao, idx_front_selecionados, idx_erros_selecionados]))
    
    # 5. Completar com fundo regular até perfazer a proporção desejada de fundo vs coração
    idx_fundo_total = np.where(y_treino == 0)[0]
    idx_fundo_disponivel = np.setdiff1d(idx_fundo_total, idx_criticos)
    
    n_fundo_alvo = int(n_coracao * proporcao_fundo)
    n_fundo_ja_incluido = np.sum(y_treino[idx_criticos] == 0)
    n_fundo_adicional = max(0, n_fundo_alvo - n_fundo_ja_incluido)
    
    if len(idx_fundo_disponivel) > n_fundo_adicional:
        idx_fundo_extra = np.random.choice(idx_fundo_disponivel, size=n_fundo_adicional, replace=False)
    else:
        idx_fundo_extra = idx_fundo_disponivel
        
    idx_finais = np.unique(np.concatenate([idx_criticos, idx_fundo_extra]))
    np.random.shuffle(idx_finais)
    
    return X_treino[idx_finais], y_treino[idx_finais], len(idx_erros_selecionados), len(idx_front_selecionados)

#---------------------------------------------------------------------

def detetar_bordas_canny(fatia, sigma_blur=1.5, canny_low=30, canny_high=90):
    """
    Suaviza uma fatia 2D [0, 255] com filtro Gaussiano e aplica o detetor de Canny.
    Devolve o mapa binário de bordas (0 ou 255, uint8).
    """
    img_suave = cv2.GaussianBlur(fatia.astype(np.float32), (7, 7), sigma_blur)
    img_u8 = np.clip(img_suave, 0, 255).astype(np.uint8)
    bordas = cv2.Canny(img_u8, canny_low, canny_high)
    return bordas

#---------------------------------------------------------------------

def detetar_circulo_hough_volume(mri_norm, raio_min=16, raio_max=42, passo_raio=2,
                                 sigma_blur=1.5, canny_low=30, canny_high=90,
                                 margem=0.18, num_candidatos=10):
    """
    Aplica Canny + Transformada de Hough Circular em todas as fatias do volume,
    exclui centros muito próximos das margens externas e re-pontua os principais
    candidatos pelo contraste interior (sangue brilhante) vs. anel (miocárdio escuro).
    """
    radii = np.arange(raio_min, raio_max, passo_raio)
    H, W, num_fatias = mri_norm.shape
    acumulador_volume = np.zeros((len(radii), H, W), dtype=np.float64)

    for i in range(num_fatias):
        bordas = detetar_bordas_canny(
            mri_norm[:, :, i],
            sigma_blur=sigma_blur,
            canny_low=canny_low,
            canny_high=canny_high
        )
        acumulador_volume += hough_circle(bordas, radii)

    # Descartar centros encostados às margens externas (parede torácica / gordura)
    if margem > 0:
        my, mx = int(H * margem), int(W * margem)
        acumulador_volume[:, :my, :] = 0
        acumulador_volume[:, H - my:, :] = 0
        acumulador_volume[:, :, :mx] = 0
        acumulador_volume[:, :, W - mx:] = 0

    accs, cxs, cys, rs = hough_circle_peaks(
        acumulador_volume,
        radii,
        min_xdistance=20,
        min_ydistance=20,
        total_num_peaks=num_candidatos,
    )

    # Re-pontuar candidatos pelo contraste entre interior (LV) e anel (MYO)
    yy, xx = np.ogrid[:H, :W]
    s_ini = max(0, num_fatias // 2 - 2)
    s_fim = min(num_fatias, num_fatias // 2 + 3)
    mri_med = np.median(mri_norm[:, :, s_ini:s_fim], axis=2)

    melhor_score = -1e18
    bx, by, br = int(cxs[0]), int(cys[0]), int(rs[0])
    for a, cx, cy, r in zip(accs, cxs, cys, rs):
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        dentro = d2 <= (0.75 * r) ** 2
        anel = (d2 >= (1.0 * r) ** 2) & (d2 <= (1.35 * r) ** 2)
        if np.any(dentro) and np.any(anel):
            int_dentro = float(np.mean(mri_med[dentro]))
            int_anel = float(np.mean(mri_med[anel]))
            contraste = max(0.0, int_dentro - int_anel)
            score = a * (0.25 + contraste / 100.0)
            if score > melhor_score:
                melhor_score = score
                bx, by, br = int(cx), int(cy), int(r)

    return bx, by, br

#---------------------------------------------------------------------

def gerar_mapa_prior_hough(shape_2d, cx, cy, raio, fator_largura=2.0):
    """
    Constrói uma característica espacial suave (Gaussian Prior) centrada no círculo
    detetado por Canny + Hough, em [0, 255].
    Preserva o coração (LV, MYO e RV adjacente) e atenua progressivamente órgãos distantes.
    """
    H, W = shape_2d
    yy, xx = np.ogrid[:H, :W]
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
    sigma_prior = max(raio * fator_largura, 1.0)
    prior = np.exp(-dist_sq / (2.0 * (sigma_prior ** 2))) * 255.0
    return prior.astype(np.float32)

#-----------------------------------------------------------------------------------

def gerar_mapa_distancia_radial_hough(shape_2d, cx, cy, raio):
    """
    Calcula a distância radial normalizada (d / R) em relação ao centro (cx, cy)
    do círculo de Hough. Invariante à translação e à escala do coração.
    """
    H, W = shape_2d
    yy, xx = np.ogrid[:H, :W]
    dist = np.hypot(xx - cx, yy - cy)
    return (dist / max(raio, 1.0)).astype(np.float32)

#-----------------------------------------------------------------------------------
def aplicar_bounding_box_hough(vol_pred, cx, cy, raio, fator_largura=2.5, fator_altura=2.5):
    """
    Aplica uma bounding box retangular centrada em (cx, cy) no pós-processamento.
    Píxeis fora da caixa passam a 0 (fundo).
    """
    H, W, _ = vol_pred.shape
    mascara_2d = mascara_bounding_box_2d((H, W), cx, cy, raio, fator_largura, fator_altura)
    vol_filtrado = vol_pred.copy()
    vol_filtrado[~mascara_2d, :] = 0
    return vol_filtrado

#-----------------------------------------------------------------------------------
def calcular_precision_recall(y_true, y_pred):
    """
    Calcula Precision e Recall para RV (1), MYO (2) e LV (3),
    bem como a média das três estruturas cardíacas.
    """
    labels = {"RV": 1, "MYO": 2, "LV": 3}
    metricas = {}

    for nome, label in labels.items():
        tp = np.logical_and(y_true == label, y_pred == label).sum()
        fp = np.logical_and(y_true != label, y_pred == label).sum()
        fn = np.logical_and(y_true == label, y_pred != label).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp == 0 else 0.0)
        recall    = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if tp == 0 else 0.0)

        metricas[nome] = {"Precision": precision, "Recall": recall}

    metricas["Media"] = {
        "Precision": np.mean([metricas[k]["Precision"] for k in ["RV", "MYO", "LV"]]),
        "Recall":    np.mean([metricas[k]["Recall"] for k in ["RV", "MYO", "LV"]]),
    }
    return metricas

#--------------------------------------------------------------------------
def mascara_bounding_box_2d(shape_2d, cx, cy, raio, fator_largura=2.5, fator_altura=2.5):
    """
    Devolve uma máscara booleana 2D (H, W) True dentro de uma bounding box centrada
    em (cx, cy) e dimensionada pelo raio do Hough.
    """
    H, W = shape_2d
    yy, xx = np.ogrid[:H, :W]

    meia_largura = max(raio * fator_largura, 1.0)
    meia_altura  = max(raio * fator_altura, 1.0)

    dentro_x = np.abs(xx - cx) <= meia_largura
    dentro_y = np.abs(yy - cy) <= meia_altura
    return dentro_x & dentro_y

#------------------------------------------------------------------------------------

def _disco_estruturante(raio):
    """Cria um elemento estruturante circular 2D com o raio indicado."""
    if raio <= 1:
        return ndimage.generate_binary_structure(2, 1)
    yy, xx = np.ogrid[-raio:raio + 1, -raio:raio + 1]
    return (xx ** 2 + yy ** 2) <= (raio ** 2)


def pos_processar_morfologia(vol_pred, min_pixeis=20, usar_abertura=False, raio_abertura=1,
                             usar_fecho=True, raio_fecho=2, preencher_buracos=True,
                             manter_maior_componente=True, raio_proximidade=4):
    """
    Pós-processamento morfológico 3D/2D para segmentação cardíaca:
    1. Abertura opcional e Fecho morfológico por classe (suaviza e fecha lacunas).
    2. Preenchimento de buracos internos em LV (3) e RV (1).
    3. Remoção de componentes pequenas (< min_pixeis) por classe/fatia.
    4. Filtro de proximidade 3D: mantém apenas o aglomerado cardíaco principal
       (maior componente conexa de (vol > 0) com tolerância de raio_proximidade),
       eliminando falsos positivos distantes (estômago, parede torácica).
    """
    H, W, num_fatias = vol_pred.shape
    vol_limpo = np.zeros_like(vol_pred)

    estrutura_conexo = ndimage.generate_binary_structure(2, 2)
    estrutura_abertura = _disco_estruturante(raio_abertura)
    estrutura_fecho = _disco_estruturante(raio_fecho)

    for z in range(num_fatias):
        fatia = vol_pred[:, :, z]
        fatia_out = np.zeros_like(fatia)

        # Ordem de prioridade: LV (3) -> MYO (2) -> RV (1) para preservar buracos preenchidos do LV
        for rotulo in [3, 2, 1]:
            mascara = (fatia == rotulo)
            if not np.any(mascara):
                continue

            if usar_abertura:
                mascara = ndimage.binary_opening(mascara, structure=estrutura_abertura)

            if usar_fecho:
                mascara = ndimage.binary_closing(mascara, structure=estrutura_fecho)

            if preencher_buracos and rotulo in (1, 3):
                mascara = ndimage.binary_fill_holes(mascara)

            # Remove componentes conexas pequenas por fatia
            rotuladas, n_comp = ndimage.label(mascara, structure=estrutura_conexo)
            if n_comp > 0:
                contagens = np.bincount(rotuladas.ravel())
                mascara_filtrada = np.zeros_like(mascara, dtype=bool)
                for comp_id in range(1, n_comp + 1):
                    if contagens[comp_id] >= min_pixeis:
                        mascara_filtrada |= (rotuladas == comp_id)
                mascara = mascara_filtrada

            fatia_out[mascara & (fatia_out == 0)] = rotulo

        vol_limpo[:, :, z] = fatia_out

    # Filtro espacial de proximidade 3D: mantém apenas o maior aglomerado cardíaco
    if manter_maior_componente and np.any(vol_limpo > 0):
        coracao_bin = (vol_limpo > 0)
        if raio_proximidade > 0:
            est_prox = _disco_estruturante(raio_proximidade)
            mascara_prox = np.zeros_like(coracao_bin, dtype=bool)
            for z in range(num_fatias):
                if np.any(coracao_bin[:, :, z]):
                    mascara_prox[:, :, z] = ndimage.binary_dilation(coracao_bin[:, :, z], structure=est_prox)
        else:
            mascara_prox = coracao_bin

        rot_3d, n_comp_3d = ndimage.label(mascara_prox, structure=ndimage.generate_binary_structure(3, 3))
        if n_comp_3d > 0:
            # Conta apenas píxeis reais do coração (não os dilatados) em cada componente 3D
            contagens_reais = np.bincount(rot_3d[coracao_bin])
            if len(contagens_reais) > 1:
                maior_id = int(np.argmax(contagens_reais[1:])) + 1
                vol_limpo[rot_3d != maior_id] = 0

    return vol_limpo

#------------------------------------------------------------------------------------

def extrair_features_estagio2_rv(mri_norm, vol_pred_estagio1):
    """
    Gera 3 características anatómicas para o Estágio 2 (especialista em RV)
    a partir da previsão de LV (3) e MYO (2) obtida no Estágio 1:
    1. Distância euclidiana à parede externa de (MYO | LV) na fatia.
    2. Intensidade calibrada pela mediana do sangue do LV previsto no paciente.
    3. Indicador binário se o píxel já pertence a (MYO | LV) no Estágio 1.
    """
    H, W, num_fatias = mri_norm.shape
    mask_lv_3d = (vol_pred_estagio1 == 3)
    if np.any(mask_lv_3d):
        mediana_lv = float(np.median(mri_norm[mask_lv_3d]))
    else:
        mediana_lv = float(np.percentile(mri_norm, 95))
    mediana_lv = max(mediana_lv, 1.0)

    lista_feat = []
    for z in range(num_fatias):
        fatia = mri_norm[:, :, z]
        mask_anel = (vol_pred_estagio1[:, :, z] == 2) | (vol_pred_estagio1[:, :, z] == 3)

        if np.any(mask_anel):
            dist_myo = ndimage.distance_transform_edt(~mask_anel).astype(np.float32)
        else:
            dist_myo = np.full((H, W), 100.0, dtype=np.float32)

        int_rel_lv = (fatia / mediana_lv).astype(np.float32)
        dentro_anel = mask_anel.astype(np.float32)

        lista_feat.append(
            np.column_stack([dist_myo.ravel(), int_rel_lv.ravel(), dentro_anel.ravel()])
        )

    return np.vstack(lista_feat)


# ------------------------------------------------------------------------------------
# Estágio 2 (RV): balanceamento em banda e histerese de limiares
# ------------------------------------------------------------------------------------

SEM_ANEL = 100.0   # mesmo valor usado em extrair_features_estagio2_rv


def balancear_rv_banda(X2_tr, y_rv_tr, dist_myo_tr,
                       prop_banda=2.5, prop_longe=0.5,
                       raio_banda=25.0, random_state=42):
    """
    Balanceia o treino do Estágio 2 (RV) dando prioridade a negativos difíceis
    próximos da parede externa de MYO|LV (0 < dist_myo <= raio_banda).
    """
    rng = np.random.default_rng(random_state)
    idx_pos = np.where(y_rv_tr == 1)[0]
    n_pos = len(idx_pos)

    # Negativos difíceis: imediatamente a seguir à parede externa de MYO|LV
    idx_banda = np.where((y_rv_tr == 0) & (dist_myo_tr > 0) & (dist_myo_tr <= raio_banda))[0]
    # Negativos fáceis: dentro do anel (MYO|LV) ou longe do coração
    idx_longe = np.where((y_rv_tr == 0) & ((dist_myo_tr == 0) | (dist_myo_tr > raio_banda)))[0]

    n_banda = min(len(idx_banda), int(n_pos * prop_banda))
    n_longe = min(len(idx_longe), int(n_pos * prop_longe))

    sel_banda = (
        rng.choice(idx_banda, size=n_banda, replace=False)
        if n_banda > 0 else np.array([], dtype=idx_pos.dtype)
    )
    sel_longe = (
        rng.choice(idx_longe, size=n_longe, replace=False)
        if n_longe > 0 else np.array([], dtype=idx_pos.dtype)
    )

    idx_finais = np.concatenate([idx_pos, sel_banda, sel_longe])
    rng.shuffle(idx_finais)
    return X2_tr[idx_finais], y_rv_tr[idx_finais]


def probabilidade_para_volume(p_flat, shape):
    """P(RV) em vetor (N_pixeis,) -> volume (H, W, S), na mesma ordem de extrair_caracteristicas_volume."""
    H, W, S = shape
    return np.moveaxis(p_flat.reshape((S, H, W)), 0, -1)


def distancia_ao_anel_volume(anel):
    """
    Distância (em píxeis) de cada píxel ao anel MYO|LV, calculada fatia a fatia em 2D
    (as fatias são anisotrópicas, por isso não se usa EDT 3D em píxeis).
    Fatias sem anel ficam a SEM_ANEL.
    """
    H, W, S = anel.shape
    dist = np.full((H, W, S), SEM_ANEL, dtype=np.float32)
    for z in range(S):
        if np.any(anel[:, :, z]):
            dist[:, :, z] = ndimage.distance_transform_edt(~anel[:, :, z])
    return dist


def calcular_dist_max_rv(gt_lista, percentil=98):
    """
    Tampa geométrica aprendida no treino: percentil da distância dos píxeis de RV do GT
    ao anel MYO|LV do GT. Chamar apenas com os volumes dos pacientes de TREINO de cada fold.
    """
    distancias = []
    for gt in gt_lista:
        anel = (gt == 2) | (gt == 3)
        d = distancia_ao_anel_volume(anel)[gt == 1]
        d_val = d[d < SEM_ANEL]
        if len(d_val) > 0:
            distancias.append(d_val)
    if not distancias:
        return None
    return float(np.percentile(np.concatenate(distancias), percentil))


def _rotular(candidatos, por_fatia):
    """Componentes conexas em 3D (6-conectividade) ou fatia a fatia (2D, rótulos únicos)."""
    if not por_fatia:
        return ndimage.label(candidatos, structure=ndimage.generate_binary_structure(3, 1))
    rotulos = np.zeros(candidatos.shape, dtype=np.int32)
    est2d = ndimage.generate_binary_structure(2, 1)
    n = 0
    for z in range(candidatos.shape[2]):
        r, k = ndimage.label(candidatos[:, :, z], structure=est2d)
        r[r > 0] += n
        rotulos[:, :, z] = r
        n += k
    return rotulos, n


def histerese_rv(p_rv, anel, dist_ao_anel, t_baixo=0.35, t_alto=0.60,
                 dist_max=None, dist_contacto=3, por_fatia=False):
    """
    Histerese de limiares para o RV (saída do estágio 2):
      forte      : P(RV) >= t_alto e junto ao anel MYO|LV -> semente
      intermédio : t_baixo <= P(RV) < t_alto              -> fica só se ligado a uma semente
      fraco      : P(RV) < t_baixo (ou > dist_max)        -> sai
    Devolve uma máscara booleana (H, W, S) do RV.
    """
    candidatos = (p_rv >= t_baixo) & ~anel
    if dist_max is not None:
        candidatos &= (dist_ao_anel <= dist_max)

    sementes = (p_rv >= t_alto) & (dist_ao_anel <= dist_contacto) & candidatos
    rotulos, _ = _rotular(candidatos, por_fatia)
    ids = np.unique(rotulos[sementes])
    return np.isin(rotulos, ids[ids > 0])


def compor_com_rv(vol_estagio1, mascara_rv):
    """Mantém LV e MYO do estágio 1 e substitui o RV pela máscara da histerese."""
    vol = vol_estagio1.copy()
    vol[vol == 1] = 0
    vol[mascara_rv & (vol == 0)] = 1
    return vol


def _metricas_rv(rv_pred, rv_gt):
    tp = np.logical_and(rv_pred, rv_gt).sum()
    fp = np.logical_and(rv_pred, ~rv_gt).sum()
    fn = np.logical_and(~rv_pred, rv_gt).sum()
    den = 2 * tp + fp + fn
    return {
        "DSC": 2 * tp / den if den > 0 else 1.0,
        # NaN (e não 1.0) quando não se prevê nada: assim um RV vazio não parece "100% preciso"
        "Prec": tp / (tp + fp) if (tp + fp) > 0 else np.nan,
        "Rec": tp / (tp + fn) if (tp + fn) > 0 else np.nan,
        "rv_vazio": bool(rv_pred.sum() == 0),
    }


def avaliar_grelha_histerese(p_rv, vol_estagio1, gt, dist_max,
                             t_baixos=(0.25, 0.35, 0.45), t_altos=(0.50, 0.60, 0.70),
                             dist_contacto=3, por_fatia=False):
    """
    Para UM volume de teste: métricas do RV para cada (t_baixo, t_alto) e para a referência
    sem histerese (limiar único 0.5). Devolve uma lista de dicionários.
    """
    anel = (vol_estagio1 == 2) | (vol_estagio1 == 3)
    dist = distancia_ao_anel_volume(anel)
    rv_gt = (gt == 1)

    linhas = [dict(config="sem histerese (0.5)", t_baixo=0.5, t_alto=0.5,
                   **_metricas_rv((p_rv >= 0.5) & ~anel, rv_gt))]
    for tb in t_baixos:
        for ta in t_altos:
            if ta < tb:
                continue
            rv = histerese_rv(p_rv, anel, dist, tb, ta, dist_max, dist_contacto, por_fatia)
            linhas.append(dict(config="histerese", t_baixo=tb, t_alto=ta,
                               **_metricas_rv(rv, rv_gt)))
    return linhas

# ------------------------------------------------------------------------------------
# Tarefa I (versão revista): normalização robusta, localização do coração e
# características multiescala com posição relativa ao coração
# ------------------------------------------------------------------------------------

def normalizar_volume_percentis(volume, p_baixo=1, p_alto=99):
    """
    Ajuste automático de contraste modificado: estica [percentil p_baixo, percentil p_alto]
    para [0, 255] e satura as caudas. Ao contrário do min-max, poucos píxeis muito
    brilhantes (gordura, artefactos) não comprimem a gama do coração.
    """
    v_baixo, v_alto = np.percentile(volume, (p_baixo, p_alto))
    if v_alto <= v_baixo:
        return np.zeros_like(volume, dtype=np.float32)
    norm = (volume - v_baixo) / (v_alto - v_baixo)
    return (np.clip(norm, 0.0, 1.0) * 255.0).astype(np.float32)


def _fatias_centrais(num_fatias):
    """Descarta ~20% das fatias em cada extremo (base e ápice), onde o LV é pouco circular."""
    k = max(1, num_fatias // 5)
    return slice(k, num_fatias - k)


def centro_movimento(mri_a, mri_b, espacamento_mm, sigma_mm=2.0, janela_mm=40.0, margem=0.15):
    """
    Estimativa grosseira do centro do coração a partir do movimento entre as duas fases:
    |fase A - fase B| é alta no coração (contrai) e baixa no resto (parado).
    1. Média de |A - B| nas fatias centrais, suavizada.
    2. Ponto de partida: zona com mais movimento à escala do coração, longe das margens.
    3. Centroide do movimento com janela gaussiana, repetido até estabilizar.
    Não usa o ground truth. Devolve (cy, cx) em píxeis.
    """
    H, W, S = mri_a.shape
    dif = np.abs(mri_a - mri_b)[:, :, _fatias_centrais(S)].mean(axis=2)
    dif = ndimage.gaussian_filter(dif, sigma_mm / espacamento_mm)
    dif = np.maximum(dif - np.median(dif), 0)

    my, mx = int(H * margem), int(W * margem)
    interior = np.zeros_like(dif)
    interior[my:H - my, mx:W - mx] = dif[my:H - my, mx:W - mx]
    escala = ndimage.gaussian_filter(interior, janela_mm / 2 / espacamento_mm)
    cy, cx = np.unravel_index(np.argmax(escala), escala.shape)

    yy, xx = np.mgrid[:H, :W]
    for _ in range(20):
        d2_mm = ((yy - cy) ** 2 + (xx - cx) ** 2) * espacamento_mm ** 2
        peso = dif * np.exp(-d2_mm / (2 * janela_mm ** 2))
        total = peso.sum()
        if total == 0:
            break
        novo_cy, novo_cx = (peso * yy).sum() / total, (peso * xx).sum() / total
        parado = np.hypot(novo_cy - cy, novo_cx - cx) < 0.1
        cy, cx = novo_cy, novo_cx
        if parado:
            break
    return float(cy), float(cx)


def localizar_coracao(mri_a, mri_b, espacamento_mm, raio_min_mm=14, raio_max_mm=36,
                      sigma_prior_mm=25.0):
    """
    Localiza o centro do LV com as duas fases (normalizadas para [0, 255]):
    1. O movimento entre fases dá a zona do coração (centro_movimento).
    2. Canny + Hough circular, com raios em mm, somado nas fatias centrais das duas fases.
    3. Votos ponderados pela proximidade ao centro do movimento, o que elimina círculos na
       gordura, coluna ou fígado, e pelo contraste sangue (interior claro) / miocárdio (anel escuro).
    Não usa o ground truth. Devolve (cy, cx, raio) em píxeis.
    """
    H, W, S = mri_a.shape
    centrais = _fatias_centrais(S)
    my, mx = centro_movimento(mri_a, mri_b, espacamento_mm)

    raios = np.unique(np.round(np.arange(raio_min_mm, raio_max_mm + 1, 2) / espacamento_mm).astype(int))
    votos = np.zeros((len(raios), H, W))
    for vol in (mri_a, mri_b):
        for z in range(S)[centrais]:
            votos += hough_circle(detetar_bordas_canny(vol[:, :, z]), raios)
    votos = ndimage.gaussian_filter(votos, (0, 2 / espacamento_mm, 2 / espacamento_mm))

    yy, xx = np.mgrid[:H, :W]
    d2_mm = ((yy - my) ** 2 + (xx - mx) ** 2) * espacamento_mm ** 2
    votos *= np.exp(-d2_mm / (2 * sigma_prior_mm ** 2))

    media = (mri_a[:, :, centrais].mean(axis=2) + mri_b[:, :, centrais].mean(axis=2)) / 2 / 255.0
    melhor, resultado = -1.0, (my, mx, float(raios[len(raios) // 2]))
    for i, r in enumerate(raios):
        ky, kx = np.mgrid[-2 * r:2 * r + 1, -2 * r:2 * r + 1]
        d = np.hypot(ky, kx)
        dentro = (d <= 0.75 * r).astype(np.float64)
        anel = ((d >= r) & (d <= 1.35 * r)).astype(np.float64)
        nucleo = dentro / dentro.sum() - anel / anel.sum()
        contraste = np.maximum(0, cv2.filter2D(media.astype(np.float64), -1, nucleo))
        pontuacao = votos[i] * (0.1 + contraste)
        if pontuacao.max() > melhor:
            melhor = pontuacao.max()
            cy, cx = np.unravel_index(np.argmax(pontuacao), pontuacao.shape)
            resultado = (float(cy), float(cx), float(r))
    return resultado


def extrair_caracteristicas_multiescala(mri_norm, centro=None, espacamento_mm=1.0,
                                        iteracoes=(1, 4, 16, 64), sigma_fixo=1.0,
                                        usar_local_std=True, usar_hessiana=True,
                                        usar_distancia=True, usar_dx_dy=True, usar_z=True):
    """
    Características por píxel de um volume, sem decimação.
    - Cascata gaussiana de sigma fixo: n passagens equivalem a sigma = sigma_fixo * sqrt(n).
      Guardar após 1, 4, 16 e 64 passagens dá sigma 1, 2, 4 e 8 px (duplica em cada nível).
      Em cada nível: média local gaussiana, magnitude do gradiente e laplaciano.
    - Desvio padrão local 5x5 e valores próprios da hessiana (sigma 2).
    - Posição relativa ao centro detetado (cy, cx): distância e deslocamentos dx, dy em mm.
      Não muda se o coração aparecer noutro sítio da imagem.
    - Posição relativa da fatia no volume (0 = primeira, 1 = última).
    Píxeis ordenados fatia a fatia, como em extrair_caracteristicas_volume.
    Devolve (X, nomes).
    """
    H, W, S = mri_norm.shape
    usar_posicao = centro is not None and (usar_distancia or usar_dx_dy)
    if usar_posicao:
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        dy = (yy - centro[0]) * espacamento_mm
        dx = (xx - centro[1]) * espacamento_mm

    blocos, nomes = [], []
    for z in range(S):
        fatia = mri_norm[:, :, z].astype(np.float32)
        feats = {"intensidade": fatia}

        suave = fatia
        for n in range(1, max(iteracoes) + 1):
            suave = ndimage.gaussian_filter(suave, sigma=sigma_fixo)
            if n in iteracoes:
                s = f"s{sigma_fixo * np.sqrt(n):g}"
                feats[f"gauss_{s}"] = suave
                feats[f"grad_{s}"] = np.hypot(ndimage.sobel(suave, axis=0), ndimage.sobel(suave, axis=1))
                feats[f"lap_{s}"] = ndimage.laplace(suave)

        if usar_local_std:
            media = ndimage.uniform_filter(fatia, size=5)
            media_quad = ndimage.uniform_filter(fatia ** 2, size=5)
            feats["std_local"] = np.sqrt(np.maximum(0.0, media_quad - media ** 2))
        if usar_hessiana:
            H_el = hessian_matrix(fatia, sigma=2.0, order="rc", use_gaussian_derivatives=False)
            feats["hess_l1"], feats["hess_l2"] = hessian_matrix_eigvals(H_el)
        if usar_posicao and usar_distancia:
            feats["dist"] = np.hypot(dy, dx)
        if usar_posicao and usar_dx_dy:
            feats["dx"], feats["dy"] = dx, dy
        if usar_z:
            feats["z"] = np.full((H, W), z / max(S - 1, 1), dtype=np.float32)

        nomes = list(feats)
        blocos.append(np.column_stack([f.ravel() for f in feats.values()]).astype(np.float32))

    return np.vstack(blocos), nomes
