import os, sys
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)  # os caminhos dos dados são relativos à raiz do projeto
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.ensemble import RandomForestClassifier

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
    balancear_rv_banda,
    calcular_dice_score,
    calcular_precision_recall,
    pos_processar_morfologia,
    extrair_features_estagio2_rv,
    probabilidade_para_volume,
    distancia_ao_anel_volume,
    calcular_dist_max_rv,
    histerese_rv,
    compor_com_rv,
    avaliar_grelha_histerese,
)

# ==========================================
# 0. CONFIGURAÇÃO
# ==========================================
SIGMA_FIXO       = 2.0
NUM_NIVEIS       = 3
WAVELET          = None
USAR_CANNY_HOUGH = True
USAR_DIST_RADIAL = True
USAR_LOCAL_STD   = True
USAR_DOG         = True
USAR_HESSIANA    = True

# Flags para comparar antes vs. depois
USAR_BANDA_RV    = True   # True: banda junto ao anel (sem class_weight) | False: baseline anterior
USAR_HISTERESE   = True   # True: histerese (sem morfologia sobreposta) | False: limiar único + morfologia
LIMIAR_PROB_RV   = 0.50   # Usado apenas se USAR_HISTERESE = False

# Parâmetros da histerese RV
T_BAIXO          = 0.25
T_ALTO           = 0.80
DIST_CONTACTO    = 3
PERCENTIL_DIST   = 98
POR_FATIA        = False

# Grelha de avaliação comparativa
GRELHA_T_BAIXOS  = (0.25, 0.35, 0.45, 0.55)
GRELHA_T_ALTOS   = (0.50, 0.65, 0.80, 0.90)

pacientes_info = [
    {
        "id": "Patient 001",
        "mri": "mini_ACDC/patient001/patient001_frame01.nii.gz",
        "gt":  "mini_ACDC/patient001/patient001_frame01_gt.nii.gz",
    },
    {
        "id": "Patient 004",
        "mri": "mini_ACDC/patient004/patient004_frame01.nii.gz",
        "gt":  "mini_ACDC/patient004/patient004_frame01_gt.nii.gz",
    },
    {
        "id": "Patient 005",
        "mri": "mini_ACDC/patient005/patient005_frame01.nii.gz",
        "gt":  "mini_ACDC/patient005/patient005_frame01_gt.nii.gz",
    },
]

cmap_coracao = ListedColormap(["blue", "green", "red"])

print("=== ETAPA 1: Carregar Dados e Extrair Características Base ===")
dados_pacientes = []
for p in pacientes_info:
    print(f"A processar {p['id']}...")
    mri_norm = normalizar_volume(load(p["mri"]))
    gt = load(p["gt"])
    X, y = extrair_caracteristicas_volume(
        mri_norm,
        gt,
        sigma_fixo=SIGMA_FIXO,
        num_niveis=NUM_NIVEIS,
        wavelet=WAVELET,
        usar_canny_hough=USAR_CANNY_HOUGH,
        usar_dist_radial=USAR_DIST_RADIAL,
        usar_local_std=USAR_LOCAL_STD,
        usar_dog=USAR_DOG,
        usar_hessiana=USAR_HESSIANA,
    )
    dados_pacientes.append({
        "id": p["id"],
        "mri": mri_norm,
        "gt": gt,
        "X": X,
        "y": y,
        "shape": mri_norm.shape,
    })

print("\n=== ETAPA 2: Classificação Hierárquica (Estágio 1: LV+MYO | Estágio 2: RV) ===")
print(f"Config Estágio 2 -> Banda={USAR_BANDA_RV} | Histerese={USAR_HISTERESE} "
      f"(tb={T_BAIXO}, ta={T_ALTO}, dist_contacto={DIST_CONTACTO}, por_fatia={POR_FATIA})")

dices_e1_folds = []
dices_e2_folds = []
prec_e2_folds = []
rec_e2_folds = []
registos_histerese = []

for fold_idx, teste in enumerate(dados_pacientes):
    treino = [d for i, d in enumerate(dados_pacientes) if i != fold_idx]
    print(f"\n--- FOLD {fold_idx + 1}: Teste em {teste['id']} ---")

    # --- ESTÁGIO 1: Modelo multiclasse base ---
    X_tr = np.vstack([d["X"] for d in treino])
    y_tr = np.concatenate([d["y"] for d in treino])
    Xb, yb = balancear_dados_treino(X_tr, y_tr, proporcao_fundo=2.0)

    rf1 = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    rf1.fit(Xb, yb)

    H_t, W_t, Z_t = teste["shape"]
    y_pred1_teste = rf1.predict(teste["X"])
    vol_pred1_teste = pos_processar_morfologia(
        np.moveaxis(y_pred1_teste.reshape((Z_t, H_t, W_t)), 0, -1)
    )
    dices_e1 = calcular_dice_score(teste["y"], np.moveaxis(vol_pred1_teste, -1, 0).ravel())
    dices_e1_folds.append(dices_e1)

    # Previsões out-of-fold nos pacientes de treino (evita fuga de informação no Estágio 2)
    X2_treino_list = []
    y_rv_treino_list = []
    for idx_a in range(len(treino)):
        pac_alvo = treino[idx_a]
        pacs_outros = [treino[idx_b] for idx_b in range(len(treino)) if idx_b != idx_a]

        X_o = np.vstack([d["X"] for d in pacs_outros])
        y_o = np.concatenate([d["y"] for d in pacs_outros])
        Xb_o, yb_o = balancear_dados_treino(X_o, y_o, proporcao_fundo=2.0)

        rf_oof = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
        rf_oof.fit(Xb_o, yb_o)

        Ha, Wa, Za = pac_alvo["shape"]
        vol_oof = pos_processar_morfologia(
            np.moveaxis(rf_oof.predict(pac_alvo["X"]).reshape((Za, Ha, Wa)), 0, -1)
        )
        dices_oof = calcular_dice_score(pac_alvo["y"], np.moveaxis(vol_oof, -1, 0).ravel())
        print(
            f"  [OOF 1 pac] {pac_alvo['id']}: "
            f"RV={dices_oof['RV']*100:.1f}%, MYO={dices_oof['MYO']*100:.1f}%, LV={dices_oof['LV']*100:.1f}%"
        )

        feat_e2_a = extrair_features_estagio2_rv(pac_alvo["mri"], vol_oof)
        X2_treino_list.append(np.hstack([pac_alvo["X"], feat_e2_a]))
        y_rv_treino_list.append((pac_alvo["y"] == 1).astype(np.int32))

    # --- ESTÁGIO 2: Especialista binário em RV ---
    X2_tr = np.vstack(X2_treino_list)
    y_rv_tr = np.concatenate(y_rv_treino_list)

    if USAR_BANDA_RV:
        # As 3 últimas colunas são [dist_myo, int_rel_lv, dentro_anel]
        X2_bal, y_rv_bal = balancear_rv_banda(X2_tr, y_rv_tr, X2_tr[:, -3])
        rf2 = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    else:
        X2_bal, y_rv_bal = balancear_dados_treino(X2_tr, y_rv_tr, proporcao_fundo=3.0)
        rf2 = RandomForestClassifier(
            n_estimators=100, max_depth=15, class_weight="balanced", n_jobs=-1, random_state=42
        )

    rf2.fit(X2_bal, y_rv_bal)

    feat_e2_teste = extrair_features_estagio2_rv(teste["mri"], vol_pred1_teste)
    X2_teste = np.hstack([teste["X"], feat_e2_teste])
    prob_rv = rf2.predict_proba(X2_teste)[:, 1]
    vol_prob_rv = probabilidade_para_volume(prob_rv, teste["shape"])

    # Tampa geométrica aprendida apenas nos pacientes de TREINO deste fold
    dist_max = calcular_dist_max_rv([d["gt"] for d in treino], percentil=PERCENTIL_DIST)
    anel_teste = (vol_pred1_teste == 2) | (vol_pred1_teste == 3)
    dist_teste = distancia_ao_anel_volume(anel_teste)

    # Avaliação da grelha de histerese neste fold (para comparar com limiar único 0.5)
    linhas = avaliar_grelha_histerese(
        vol_prob_rv, vol_pred1_teste, teste["gt"], dist_max,
        t_baixos=GRELHA_T_BAIXOS,
        t_altos=GRELHA_T_ALTOS,
        dist_contacto=DIST_CONTACTO,
        por_fatia=POR_FATIA,
    )
    registos_histerese.extend(linhas)

    # Combinação final: manter LV (3) e MYO (2) do Estágio 1, e substituir apenas o RV (1)
    if USAR_HISTERESE:
        mascara_rv = histerese_rv(
            vol_prob_rv, anel_teste, dist_teste,
            t_baixo=T_BAIXO, t_alto=T_ALTO, dist_max=dist_max,
            dist_contacto=DIST_CONTACTO, por_fatia=POR_FATIA,
        )
        vol_final = compor_com_rv(vol_pred1_teste, mascara_rv)
        titulo_pred = f"RF Hierárquico + Histerese RV\n(tb={T_BAIXO}, ta={T_ALTO})"
    else:
        vol_final = vol_pred1_teste.copy()
        mask_fora_anel = ~anel_teste
        vol_final[mask_fora_anel] = np.where(vol_prob_rv[mask_fora_anel] >= LIMIAR_PROB_RV, 1, 0)
        vol_final = pos_processar_morfologia(vol_final)
        titulo_pred = f"RF Hierárquico (Estágio 2)\n(limiar={LIMIAR_PROB_RV})"

    y_pred_final = np.moveaxis(vol_final, -1, 0).ravel()
    dices_e2 = calcular_dice_score(teste["y"], y_pred_final)
    pr_e2 = calcular_precision_recall(teste["y"], y_pred_final)

    dices_e2_folds.append(dices_e2)
    prec_e2_folds.append({k: pr_e2[k]["Precision"] for k in ["RV", "MYO", "LV", "Media"]})
    rec_e2_folds.append({k: pr_e2[k]["Recall"] for k in ["RV", "MYO", "LV", "Media"]})

    dist_txt = f"{dist_max:.1f} px" if dist_max is not None else "None"
    print(
        f"  dist_max treino (p{PERCENTIL_DIST}): {dist_txt}\n"
        f"  Estágio 1 (Base)       : RV={dices_e1['RV']*100:.1f}%, MYO={dices_e1['MYO']*100:.1f}%, "
        f"LV={dices_e1['LV']*100:.1f}% | Média={dices_e1['Media']*100:.1f}%\n"
        f"  Estágio 2 (Final)      : RV={dices_e2['RV']*100:.1f}%, MYO={dices_e2['MYO']*100:.1f}%, "
        f"LV={dices_e2['LV']*100:.1f}% | Média={dices_e2['Media']*100:.1f}%"
    )

    fatia_idx = Z_t // 2
    fatia_img = teste["mri"][:, :, fatia_idx]
    fatia_gt = teste["gt"][:, :, fatia_idx]
    fatia_pred = vol_final[:, :, fatia_idx]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(fatia_img, cmap="gray")
    axes[0].set_title(f"{teste['id']} - Fatia Original ({fatia_idx})")
    axes[0].axis("off")

    axes[1].imshow(fatia_img, cmap="gray")
    axes[1].imshow(
        np.ma.masked_where(fatia_gt == 0, fatia_gt),
        cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest",
    )
    axes[1].set_title("Referência do Médico (GT)")
    axes[1].axis("off")

    axes[2].imshow(fatia_img, cmap="gray")
    axes[2].imshow(
        np.ma.masked_where(fatia_pred == 0, fatia_pred),
        cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest",
    )
    axes[2].set_title(
        f"{titulo_pred}\nDSC Médio: {dices_e2['Media']*100:.1f}% (RV: {dices_e2['RV']*100:.1f}%)"
    )
    axes[2].axis("off")

    plt.suptitle(f"Fold {fold_idx + 1} - {teste['id']} (Azul: RV | Verde: MYO | Vermelho: LV)", fontsize=13)
    plt.tight_layout()
    plt.show()

print("\n" + "=" * 75)
print("=== RESUMO CLASSIFICAÇÃO HIERÁRQUICA (Média ± Desvio Padrão) ===")
print("=" * 75)
for reg in ["RV", "MYO", "LV", "Media"]:
    e1_vals = [d[reg] * 100 for d in dices_e1_folds]
    e2_vals = [d[reg] * 100 for d in dices_e2_folds]
    p_vals = [p[reg] * 100 for p in prec_e2_folds]
    r_vals = [r[reg] * 100 for r in rec_e2_folds]
    print(
        f"{reg:6s} | Estágio 1: {np.mean(e1_vals):5.2f}% | "
        f"Hierárquico: {np.mean(e2_vals):5.2f}±{np.std(e2_vals):4.2f}% | "
        f"Prec: {np.mean(p_vals):5.2f}% | Rec: {np.mean(r_vals):5.2f}%"
    )

print("\n" + "=" * 75)
print("=== GRELHA HISTERESE RV (Média nos 3 folds) ===")
print("=" * 75)
chaves = sorted({(r["config"], r["t_baixo"], r["t_alto"]) for r in registos_histerese})
for cfg, tb, ta in chaves:
    grupo = [
        r for r in registos_histerese
        if (r["config"], r["t_baixo"], r["t_alto"]) == (cfg, tb, ta)
    ]
    dsc = np.mean([r["DSC"] for r in grupo]) * 100
    precs = [r["Prec"] for r in grupo]
    recs = [r["Rec"] for r in grupo]
    prec = np.nanmean(precs) * 100 if not np.all(np.isnan(precs)) else np.nan
    rec = np.nanmean(recs) * 100 if not np.all(np.isnan(recs)) else np.nan
    vazios = sum(r["rv_vazio"] for r in grupo)
    print(
        f"{cfg:20s} | tb={tb:.2f}, ta={ta:.2f} | "
        f"DSC={dsc:5.2f}% | Prec={prec:5.2f}% | Rec={rec:5.2f}% | vazios={vazios}"
    )