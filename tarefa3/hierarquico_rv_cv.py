import os, sys
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)  # os caminhos dos dados são relativos à raiz do projeto
import re
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Evita erro Tkinter com n_jobs=-1 (este script só guarda PNGs)
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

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
PASTA_DADOS       = "reduced_set"
USAR_TODOS_FRAMES = False  # False: 1 frame/paciente (~50 vols) | True: ambos (~100 vols)
MAX_PACIENTES     = None     # Teste rápido! Depois muda para None para correr os 50

N_FOLDS           = 5      # Validação cruzada externa (por paciente)
N_FOLDS_OOF       = 4      # OOF interno para o Estágio 2 (por paciente)
MAX_AMOSTRAS_RF   = 200_000  # Limita amostras por RF para correr rápido (None = tudo)

SIGMA_FIXO        = 2.0
NUM_NIVEIS        = 3
WAVELET           = None
USAR_CANNY_HOUGH  = True
USAR_DIST_RADIAL  = True
USAR_LOCAL_STD    = True
USAR_DOG          = True
USAR_HESSIANA     = True

USAR_BANDA_RV     = True
USAR_HISTERESE    = True
LIMIAR_PROB_RV    = 0.50

T_BAIXO           = 0.45
T_ALTO            = 0.80
DIST_CONTACTO     = 3
PERCENTIL_DIST    = 98
POR_FATIA         = False

GRELHA_T_BAIXOS   = (0.25, 0.35, 0.45, 0.55)
GRELHA_T_ALTOS    = (0.50, 0.65, 0.80, 0.90)

PASTA_PLOTS       = Path("resultados/tarefa3/hierarquico")
MAX_PLOTS_FOLD    = 1      # Guarda 1 imagem PNG por fold (0 para desativar)


def descobrir_pacientes(pasta_base, usar_todos_frames=False, max_pacientes=None):
    """
    Percorre todas as subpastas patient* em pasta_base, encontra pares (MRI, GT)
    a partir de *_gt.nii.gz e agrupa os volumes por ID de paciente.
    """
    base = Path(pasta_base)
    pacientes = []

    for pasta_pac in sorted(p for p in base.glob("patient*") if p.is_dir()):
        gt_files = sorted(pasta_pac.glob("*_gt.nii.gz"))
        if not gt_files:
            continue

        volumes = []
        for gt_path in gt_files:
            mri_path = gt_path.with_name(gt_path.name.replace("_gt.nii.gz", ".nii.gz"))
            if not mri_path.exists():
                continue
            m = re.search(r"frame(\d+)", gt_path.name)
            frame_num = int(m.group(1)) if m else -1
            volumes.append({
                "id": f"{pasta_pac.name}_f{frame_num:02d}" if frame_num >= 0 else gt_path.stem,
                "frame_num": frame_num,
                "mri": str(mri_path),
                "gt": str(gt_path),
            })

        volumes.sort(key=lambda v: v["frame_num"])
        if not volumes:
            continue
        if not usar_todos_frames:
            volumes = volumes[:1]

        pacientes.append({"id": pasta_pac.name, "volumes": volumes})

    if max_pacientes is not None:
        pacientes = pacientes[:max_pacientes]
    return pacientes


def _subamostrar_se_preciso(X, y, max_n, seed=42):
    if max_n is None or len(y) <= max_n:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=max_n, replace=False)
    return X[idx], y[idx]


def guardar_figura_comparacao(v_teste, vol_final, dices_e2, fold_idx, pasta_saida):
    cmap_coracao = ListedColormap(["blue", "green", "red"])
    fatia_idx = v_teste["shape"][2] // 2
    fatia_img = v_teste["mri"][:, :, fatia_idx]
    fatia_gt = v_teste["gt"][:, :, fatia_idx]
    fatia_pred = vol_final[:, :, fatia_idx]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(fatia_img, cmap="gray")
    axes[0].set_title(f"{v_teste['id']} - Fatia ({fatia_idx})")
    axes[0].axis("off")

    axes[1].imshow(fatia_img, cmap="gray")
    axes[1].imshow(
        np.ma.masked_where(fatia_gt == 0, fatia_gt),
        cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest",
    )
    axes[1].set_title("Referência (GT)")
    axes[1].axis("off")

    axes[2].imshow(fatia_img, cmap="gray")
    axes[2].imshow(
        np.ma.masked_where(fatia_pred == 0, fatia_pred),
        cmap=cmap_coracao, vmin=1, vmax=3, alpha=0.55, interpolation="nearest",
    )
    axes[2].set_title(
        f"Hierárquico + Histerese\nDSC Médio: {dices_e2['Media']*100:.1f}% (RV: {dices_e2['RV']*100:.1f}%)"
    )
    axes[2].axis("off")

    plt.suptitle(f"Fold {fold_idx + 1} - {v_teste['id']} (Azul: RV | Verde: MYO | Vermelho: LV)", fontsize=13)
    plt.tight_layout()
    pasta_saida.mkdir(parents=True, exist_ok=True)
    plt.savefig(pasta_saida / f"fold{fold_idx + 1}_{v_teste['id']}.png", dpi=120)
    plt.close(fig)


# ==========================================
# 1. DESCOBRIR E EXTRAIR CARACTERÍSTICAS
# ==========================================
t0 = time.time()
pacientes = descobrir_pacientes(
    PASTA_DADOS, usar_todos_frames=USAR_TODOS_FRAMES, max_pacientes=MAX_PACIENTES
)
total_vols = sum(len(p["volumes"]) for p in pacientes)
print(f"=== ETAPA 1: {len(pacientes)} pacientes ({total_vols} volumes) em '{PASTA_DADOS}' ===")

cont = 0
for pac in pacientes:
    for v in pac["volumes"]:
        cont += 1
        print(f"  [{cont:3d}/{total_vols}] A extrair {v['id']}...")
        mri_norm = normalizar_volume(load(v["mri"])).astype(np.float32)
        gt = load(v["gt"])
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
        v["mri"] = mri_norm
        v["gt"] = gt
        v["X"] = X.astype(np.float32)
        v["y"] = y
        v["shape"] = mri_norm.shape

print(f"Extração concluída em {time.time() - t0:.1f} s.")

# ==========================================
# 2. VALIDAÇÃO CRUZADA K-FOLD POR PACIENTE
# ==========================================
n_splits = min(N_FOLDS, len(pacientes))
kf_ext = KFold(n_splits=n_splits, shuffle=True, random_state=42)

print(f"\n=== ETAPA 2: {n_splits}-Fold CV (OOF interno: até {N_FOLDS_OOF}-fold) ===")
print(f"Config -> TodosFrames={USAR_TODOS_FRAMES} | Banda={USAR_BANDA_RV} | Histerese={USAR_HISTERESE} "
      f"(tb={T_BAIXO}, ta={T_ALTO}, dist_contacto={DIST_CONTACTO}, por_fatia={POR_FATIA})")

dices_e1_vols = []
dices_e2_vols = []
prec_e2_vols = []
rec_e2_vols = []
registos_histerese = []

for fold_idx, (idx_tr, idx_te) in enumerate(kf_ext.split(pacientes)):
    tf = time.time()
    treino_pacs = [pacientes[i] for i in idx_tr]
    teste_pacs = [pacientes[i] for i in idx_te]

    treino_vols = [v for p in treino_pacs for v in p["volumes"]]
    teste_vols = [v for p in teste_pacs for v in p["volumes"]]

    print(f"\n--- FOLD {fold_idx + 1}/{n_splits}: {len(treino_pacs)} pacs treino ({len(treino_vols)} vols) | "
          f"{len(teste_pacs)} pacs teste ({len(teste_vols)} vols) ---")

    # --- ESTÁGIO 1: balancear volume a volume antes do vstack (poupa RAM) ---
    X1_list, y1_list = [], []
    for k, v in enumerate(treino_vols):
        Xb_v, yb_v = balancear_dados_treino(v["X"], v["y"], proporcao_fundo=2.0, random_state=42 + k)
        X1_list.append(Xb_v)
        y1_list.append(yb_v)
    X1_bal, y1_bal = _subamostrar_se_preciso(np.vstack(X1_list), np.concatenate(y1_list), MAX_AMOSTRAS_RF, seed=42 + fold_idx)

    rf1 = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    rf1.fit(X1_bal, y1_bal)
    del X1_list, y1_list, X1_bal, y1_bal

    # --- OOF interno por paciente (para gerar features do Estágio 2 sem fuga) ---
    n_oof = min(N_FOLDS_OOF, len(treino_pacs))
    kf_oof = KFold(n_splits=n_oof, shuffle=True, random_state=42 + fold_idx)

    X2_list, y2_list = [], []
    for oof_idx, (o_tr, o_val) in enumerate(kf_oof.split(treino_pacs)):
        vols_o_tr = [v for i in o_tr for v in treino_pacs[i]["volumes"]]
        vols_o_val = [v for i in o_val for v in treino_pacs[i]["volumes"]]

        Xo_list, yo_list = [], []
        for k, v in enumerate(vols_o_tr):
            Xb_o, yb_o = balancear_dados_treino(v["X"], v["y"], proporcao_fundo=2.0, random_state=100 * oof_idx + k)
            Xo_list.append(Xb_o)
            yo_list.append(yb_o)

        rf_oof = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
        Xo_sub, yo_sub = _subamostrar_se_preciso(np.vstack(Xo_list), np.concatenate(yo_list), MAX_AMOSTRAS_RF, seed=100 * fold_idx + oof_idx)
        rf_oof.fit(Xo_sub, yo_sub)
        del Xo_list, yo_list, Xo_sub, yo_sub

        for k, v_alvo in enumerate(vols_o_val):
            Ha, Wa, Za = v_alvo["shape"]
            vol_oof = pos_processar_morfologia(
                np.moveaxis(rf_oof.predict(v_alvo["X"]).reshape((Za, Ha, Wa)), 0, -1)
            )
            feat_e2_a = extrair_features_estagio2_rv(v_alvo["mri"], vol_oof)
            X2_a = np.hstack([v_alvo["X"], feat_e2_a.astype(np.float32)])
            y_rv_a = (v_alvo["y"] == 1).astype(np.int32)

            if USAR_BANDA_RV:
                # feat_e2_a[:, 0] é dist_myo
                X2_b, y_rv_b = balancear_rv_banda(
                    X2_a, y_rv_a, feat_e2_a[:, 0], random_state=1000 * oof_idx + k
                )
            else:
                X2_b, y_rv_b = balancear_dados_treino(
                    X2_a, y_rv_a, proporcao_fundo=3.0, random_state=1000 * oof_idx + k
                )
            X2_list.append(X2_b)
            y2_list.append(y_rv_b)

    # --- ESTÁGIO 2: especialista binário em RV ---
    X2_bal, y2_bal = _subamostrar_se_preciso(np.vstack(X2_list), np.concatenate(y2_list), MAX_AMOSTRAS_RF, seed=200 + fold_idx)
    del X2_list, y2_list

    if USAR_BANDA_RV:
        rf2 = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    else:
        rf2 = RandomForestClassifier(
            n_estimators=100, max_depth=15, class_weight="balanced", n_jobs=-1, random_state=42
        )
    rf2.fit(X2_bal, y2_bal)
    del X2_bal, y2_bal

    # Tampa geométrica aprendida APENAS nos volumes de treino deste fold
    dist_max = calcular_dist_max_rv([v["gt"] for v in treino_vols], percentil=PERCENTIL_DIST)
    print(f"  dist_max treino (p{PERCENTIL_DIST}): {dist_max:.1f} px" if dist_max is not None else "  dist_max: None")

    # --- AVALIAÇÃO NOS VOLUMES DE TESTE ---
    e1_fold, e2_fold = [], []
    for t_idx, v_teste in enumerate(teste_vols):
        H_t, W_t, Z_t = v_teste["shape"]
        vol_pred1 = pos_processar_morfologia(
            np.moveaxis(rf1.predict(v_teste["X"]).reshape((Z_t, H_t, W_t)), 0, -1)
        )
        dices_e1 = calcular_dice_score(v_teste["y"], np.moveaxis(vol_pred1, -1, 0).ravel())
        dices_e1_vols.append({"id": v_teste["id"], **dices_e1})
        e1_fold.append(dices_e1)

        feat_e2_t = extrair_features_estagio2_rv(v_teste["mri"], vol_pred1)
        X2_t = np.hstack([v_teste["X"], feat_e2_t.astype(np.float32)])
        vol_prob_rv = probabilidade_para_volume(rf2.predict_proba(X2_t)[:, 1], v_teste["shape"])

        anel_t = (vol_pred1 == 2) | (vol_pred1 == 3)
        dist_t = distancia_ao_anel_volume(anel_t)

        linhas = avaliar_grelha_histerese(
            vol_prob_rv, vol_pred1, v_teste["gt"], dist_max,
            t_baixos=GRELHA_T_BAIXOS,
            t_altos=GRELHA_T_ALTOS,
            dist_contacto=DIST_CONTACTO,
            por_fatia=POR_FATIA,
        )
        registos_histerese.extend(linhas)

        if USAR_HISTERESE:
            mascara_rv = histerese_rv(
                vol_prob_rv, anel_t, dist_t,
                t_baixo=T_BAIXO, t_alto=T_ALTO, dist_max=dist_max,
                dist_contacto=DIST_CONTACTO, por_fatia=POR_FATIA,
            )
            vol_final = compor_com_rv(vol_pred1, mascara_rv)
        else:
            vol_final = vol_pred1.copy()
            vol_final[~anel_t] = np.where(vol_prob_rv[~anel_t] >= LIMIAR_PROB_RV, 1, 0)
            vol_final = pos_processar_morfologia(vol_final)

        y_pred_final = np.moveaxis(vol_final, -1, 0).ravel()
        dices_e2 = calcular_dice_score(v_teste["y"], y_pred_final)
        pr_e2 = calcular_precision_recall(v_teste["y"], y_pred_final)

        dices_e2_vols.append({"id": v_teste["id"], **dices_e2})
        prec_e2_vols.append({k: pr_e2[k]["Precision"] for k in ["RV", "MYO", "LV", "Media"]})
        rec_e2_vols.append({k: pr_e2[k]["Recall"] for k in ["RV", "MYO", "LV", "Media"]})
        e2_fold.append(dices_e2)

        if t_idx < MAX_PLOTS_FOLD:
            guardar_figura_comparacao(v_teste, vol_final, dices_e2, fold_idx, PASTA_PLOTS)

    print(
        f"  Fold {fold_idx + 1} ({time.time() - tf:.1f} s) | "
        f"E1: RV={np.mean([d['RV'] for d in e1_fold])*100:.1f}%, "
        f"Média={np.mean([d['Media'] for d in e1_fold])*100:.1f}% | "
        f"E2: RV={np.mean([d['RV'] for d in e2_fold])*100:.1f}%, "
        f"MYO={np.mean([d['MYO'] for d in e2_fold])*100:.1f}%, "
        f"LV={np.mean([d['LV'] for d in e2_fold])*100:.1f}%, "
        f"Média={np.mean([d['Media'] for d in e2_fold])*100:.1f}%"
    )

# ==========================================
# 3. RESUMO GLOBAL, PIORES/MELHORES E GRELHA
# ==========================================
print("\n" + "=" * 75)
print(f"=== RESUMO GLOBAL ({len(dices_e2_vols)} volumes em {n_splits} folds) ===")
print("=" * 75)
for reg in ["RV", "MYO", "LV", "Media"]:
    e1_vals = [d[reg] * 100 for d in dices_e1_vols]
    e2_vals = [d[reg] * 100 for d in dices_e2_vols]
    p_vals = [p[reg] * 100 for p in prec_e2_vols]
    r_vals = [r[reg] * 100 for r in rec_e2_vols]
    print(
        f"{reg:6s} | Estágio 1: {np.mean(e1_vals):5.2f}±{np.std(e1_vals):4.2f}% | "
        f"Hierárquico: {np.mean(e2_vals):5.2f}±{np.std(e2_vals):4.2f}% | "
        f"Prec: {np.mean(p_vals):5.2f}% | Rec: {np.mean(r_vals):5.2f}%"
    )

ordenado_rv = sorted(dices_e2_vols, key=lambda d: d["RV"])
print("\nPiores 5 volumes (RV): " + ", ".join(f"{d['id']}={d['RV']*100:.1f}%" for d in ordenado_rv[:5]))
print("Melhores 5 volumes (RV): " + ", ".join(f"{d['id']}={d['RV']*100:.1f}%" for d in ordenado_rv[-5:][::-1]))

print("\n" + "=" * 75)
print(f"=== GRELHA HISTERESE RV (Média nos {len(dices_e2_vols)} volumes) ===")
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