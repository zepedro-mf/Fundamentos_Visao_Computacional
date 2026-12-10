from file_io import load
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
import pywt
import cv2
from skimage.transform import hough_circle, hough_circle_peaks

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

def extrair_caracteristicas_completas(fatia, sigma_fixo=1.0, num_niveis=3, wavelet='haar', prior_hough=None):
    """
    Extrai o espaço de características multiescala pixel a pixel sem decimação:
    1. Intensidade original (1 feature)
    2. Pirâmide Gaussiana iterativa: aplica repetidamente o mesmo sigma_fixo sobre 
       a imagem já filtrada (convolução em cascata). Em cada nível extrai:
       - Imagem suavizada acumulada
       - Gradiente de Sobel (magnitude + cos(θ) e sin(θ))
       - Laplaciano
       (num_niveis x 5 features)
    3. Coeficientes da Wavelet Estacionária (SWT): cA, cH, cV, cD (4 features se wavelet != None)
    4. Prior geométrico Canny + Hough Circular (1 feature se prior_hough != None)
    """
    features = []
    
    features.append(fatia.ravel())
    
    # Cada iteração reutiliza o resultado anterior: I_k = I_{k-1} * G(sigma_fixo)
    img_filtrada = fatia.copy()
    
    for nivel in range(num_niveis):
        img_filtrada = ndimage.gaussian_filter(img_filtrada, sigma=sigma_fixo)
        features.append(img_filtrada.ravel())
        
        # Gradiente de Sobel: Magnitude e Orientação Direcional contínua (cos e sin)
        gx = ndimage.sobel(img_filtrada, axis=0)
        gy = ndimage.sobel(img_filtrada, axis=1)
        gradiente = np.hypot(gx, gy)
        features.append(gradiente.ravel())
        
        # Componentes trigonométricas contínuas da orientação angular
        # epsilon=1e-6 previne divisão por zero em zonas planas
        cos_theta = gx / (gradiente + 1e-6)
        sin_theta = gy / (gradiente + 1e-6)
        features.append(cos_theta.ravel())
        features.append(sin_theta.ravel())
        
        # Laplaciano do nível atual
        laplaciano = ndimage.laplace(img_filtrada)
        features.append(laplaciano.ravel())
        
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
        
    X = np.column_stack(features)
    return X

#-------------------------------------------------------------------------------------------------------------

def extrair_caracteristicas_volume(mri_norm, gt=None, sigma_fixo=1.0, num_niveis=3,
                                   wavelet='haar', usar_canny_hough=False, fator_largura_hough=2.0):
    """
    Percorre todas as fatias 2D do volume 3D, extrai o espaço de características
    completo de cada fatia e empilha tudo numa matriz global X e vetor y.
    """
    H, W, num_fatias = mri_norm.shape
    prior_hough = None
    if usar_canny_hough:
        cx, cy, raio = detetar_circulo_hough_volume(mri_norm)
        prior_hough = gerar_mapa_prior_hough((H, W), cx, cy, raio, fator_largura=fator_largura_hough)

    lista_X = []
    lista_y = []
    
    for i in range(num_fatias):
        fatia_mri = mri_norm[:, :, i]
        
        X_fatia = extrair_caracteristicas_completas(
            fatia_mri,
            sigma_fixo=sigma_fixo,
            num_niveis=num_niveis,
            wavelet=wavelet,
            prior_hough=prior_hough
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

def gerar_nomes_caracteristicas(num_niveis, wavelet=None, usar_canny_hough=False):
    """Gera automaticamente a lista de legendas consoante os níveis, wavelet e prior Hough."""
    nomes = ["1. Intensidade Original"]
    idx = 2
    
    for nivel in range(1, num_niveis + 1):
        nomes.append(f"{idx}. Gaussiana Nível {nivel}")
        nomes.append(f"{idx+1}. Gradiente Nível {nivel}")
        nomes.append(f"{idx+2}. Orientação cos(θ) Nível {nivel}")
        nomes.append(f"{idx+3}. Orientação sin(θ) Nível {nivel}")
        nomes.append(f"{idx+4}. Laplaciano Nível {nivel}")
        idx += 5
        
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
        
    return nomes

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
    que estão localizados nas fronteiras entre estruturas usando Morfologia.
    Devolve um array 1D com os índices desses píxeis no volume aplanado.
    """
    num_fatias = gt_volume.shape[2]
    mascara_fronteiras = np.zeros_like(gt_volume, dtype=bool)
    
    estrutura = ndimage.generate_binary_structure(2, 1)
    
    for i in range(num_fatias):
        fatia_gt = gt_volume[:, :, i]
        
        dilatada = ndimage.grey_dilation(fatia_gt, footprint=estrutura)
        erodida  = ndimage.grey_erosion(fatia_gt, footprint=estrutura)
        
        fronteira_fatia = (dilatada != erodida) & (dilatada > 0)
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

def detetar_circulo_hough_volume(mri_norm, raio_min=20, raio_max=46, passo_raio=2,
                                 sigma_blur=1.5, canny_low=30, canny_high=90):
    """
    Aplica Canny + Transformada de Hough Circular em todas as fatias do volume e
    acumula os votos no espaço de parâmetros para localizar de forma robusta
    o centro (cx, cy) e o raio dominante do Ventrículo Esquerdo.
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

    _, cx, cy, rad = hough_circle_peaks(acumulador_volume, radii, total_num_peaks=1)
    return int(cx[0]), int(cy[0]), int(rad[0])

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