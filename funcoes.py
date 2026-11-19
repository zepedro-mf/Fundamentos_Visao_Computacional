from file_io import load
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
import pywt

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

def extrair_caracteristicas_completas(fatia, num_niveis=4, wavelet='haar'):
    """
    Extrai o espaço de características multiescala pixel a pixel sem decimação:
    1. Intensidade original (1 feature)
    2. Pirâmide Gaussiana iterativa: aplica repetidamente o mesmo sigma_fixo=1.0 sobre 
       a imagem já filtrada (convolução em cascata). Em cada nível extrai:
       - Imagem suavizada acumulada
       - Gradiente de Sobel
       - Laplaciano
       (num_niveis x 3 features)
    3. Coeficientes da Wavelet Estacionária (SWT): cA, cH, cV, cD (4 features se wavelet != None)
    
    Total com N níveis: 1 + (N x 3) [+ 4 se wavelet ativa] características por pixel.
    """
    sigma_fixo = 1.0
    features = []
    
    features.append(fatia.ravel())
    
    # Cada iteração reutiliza o resultado anterior: I_k = I_{k-1} * G(sigma_fixo)
    img_filtrada = fatia.copy()
    
    for nivel in range(num_niveis):
        img_filtrada = ndimage.gaussian_filter(img_filtrada, sigma=sigma_fixo)
        features.append(img_filtrada.ravel())
        
        gx = ndimage.sobel(img_filtrada, axis=0)
        gy = ndimage.sobel(img_filtrada, axis=1)
        gradiente = np.hypot(gx, gy)
        features.append(gradiente.ravel())
        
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
        
    X = np.column_stack(features)
    return X

#-------------------------------------------------------------------------------------------------------------

def extrair_caracteristicas_volume(mri_norm, gt=None, num_niveis=4, wavelet='haar'):
    """
    Percorre todas as fatias 2D do volume 3D, extrai o espaço de características
    completo de cada fatia e empilha tudo numa matriz global X e vetor y.
    """
    num_fatias = mri_norm.shape[2]
    lista_X = []
    lista_y = []
    
    for i in range(num_fatias):
        fatia_mri = mri_norm[:, :, i]
        
        X_fatia = extrair_caracteristicas_completas(
            fatia_mri,
            num_niveis=num_niveis,
            wavelet=wavelet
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

def gerar_nomes_caracteristicas(num_niveis, wavelet=None):
    """Gera automaticamente a lista de legendas consoante os níveis e wavelet."""
    nomes = ["1. Intensidade Original"]
    idx = 2
    
    for nivel in range(1, num_niveis + 1):
        nomes.append(f"{idx}. Gaussiana Nível {nivel}")
        nomes.append(f"{idx+1}. Gradiente Nível {nivel}")
        nomes.append(f"{idx+2}. Laplaciano Nível {nivel}")
        idx += 3
        
    if wavelet is not None:
        nomes.extend([
            f"{idx}. SWT cA (Aprox)",
            f"{idx+1}. SWT cH (Horiz)",
            f"{idx+2}. SWT cV (Vert)",
            f"{idx+3}. SWT cD (Diag)"
        ])
        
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