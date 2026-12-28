import os, sys
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)  # os caminhos dos dados são relativos à raiz do projeto
import re
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
    extrair_indices_fronteira,
    calcular_dice_score,
    calcular_precision_recall,
    pos_processar_morfologia,
)

# ==========================================
# 0. CONFIGURAÇÃO
# ==========================================
PASTA_DADOS       = "reduced_set"
MAX_PACIENTES     = 10       # Teste rápido (~2 min). Muda para None para correr os 40
N_FOLDS           = 5        # 5-Fold CV externa por paciente
N_FOLDS_OOF       = 4        # OOF interno para minerar erros reais sem fuga
MAX_AMOSTRAS_RF   = 200_000

SIGMA_FIXO        = 2.0
NUM_NIVEIS        = 3
WAVELET           = None
USAR_CANNY_HOUGH  = True
USAR_DIST_RADIAL  = True
USAR_LOCAL_STD    = True
USAR_DOG          = True
USAR_HESSIANA     = True

PROPORCAO_FUNDO   = 2.0
MAX_FRAC_ERROS    = 0.25     # Fração controlada de erros OOF face ao nº de píxeis de coração
MAX_FRAC_FRONT    = 0.40     # Fração controlada de fronteiras face ao nº de píxeis de coração
PASTA_SAIDA       = Path("resultados/tarefa2")

VARIANTES = [
    ("1. Base (sem realim.)",       False, False),
    ("2. Só Fronteiras (gt>0)",     True,  False),
    ("3. Só Erros OOF (FP+conf)",   False, True),
    ("4. Fronteiras + Erros OOF",   True,  True),
]


def descobrir_volumes(pasta_base, max_pacientes=None):
    base = Path(pasta_base)
    volumes = []
    for pasta_pac in sorted(p for p in base.glob("patient*") if p.is_dir()):
        gt_files = sorted(pasta_pac.glob("*_gt.nii.gz"))
        if not gt_files:
            continue
        gt_path = gt_files[0]
        mri_path = gt_path.with_name(gt_path.name.replace("_gt.nii.gz", ".nii.gz"))
        if not mri_path.exists():
            continue
        m = re.search(r"frame(\d+)", gt_path.name)
        frame_num = int(m.group(1)) if m else -1
        volumes.append({
            "id": f"{pasta_pac.name}_f{frame_num:02d}" if frame_num >= 0 else gt_path.stem,
            "mri_path": str(mri_path),
            "gt_path": str(gt_path),
        })
        if max_pacientes is not None and len(volumes) >= max_pacientes:
            break
    return volumes


def subamostrar(X, y, max_n, seed=42):
    if max_n is None or len(y) <= max_n:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=max_n, replace=False)
    return X[idx], y[idx]


def balancear_volume_variante(X, y, idx_front, y_pred_oof, usar_front, usar_erros,
                              prop_fundo=2.0, max_frac_erros=0.25, max_frac_front=0.40,
                              seed=42):
    """
    Constrói o conjunto de treino de um volume para uma das 4 variantes da Tarefa II.
    Usa previsões OOF (fora da amostra) para evitar reforçar ruído memorizado.
    """
    rng = np.random.default_rng(seed)
    idx_coracao = np.where(y > 0)[0]
    n_coracao = len(idx_coracao)
    if n_coracao == 0:
        return balancear_dados_treino(X, y, proporcao_fundo=prop_fundo, random_state=seed)

    partes = [idx_coracao]

    if usar_front and len(idx_front) > 0:
        n_f = min(len(idx_front), int(n_coracao * max_frac_front))
        partes.append(rng.choice(idx_front, size=n_f, replace=False))

    if usar_erros and y_pred_oof is not None:
        # Falsos positivos de fundo (gt == 0 & pred > 0) + confusões cardíacas (gt > 0 & pred != gt)
        idx_fp = np.where((y == 0) & (y_pred_oof > 0))[0]
        idx_conf = np.where((y > 0) & (y_pred_oof != y))[0]

        n_max_fp = int(n_coracao * max_frac_erros)
        if len(idx_fp) > n_max_fp:
            idx_fp = rng.choice(idx_fp, size=n_max_fp, replace=False)
        partes.append(idx_fp)

        # Reforça ligeiramente (com repetição controlada) confusões entre estruturas cardíacas
        n_max_conf = int(n_coracao * (max_frac_erros * 0.5))
        if len(idx_conf) > 0 and n_max_conf > 0:
            n_c = min(len(idx_conf), n_max_conf)
            partes.append(rng.choice(idx_conf, size=n_c, replace=False))

    idx_criticos = np.concatenate(partes)
    idx_unicos = np.unique(idx_criticos)

    # Completa com fundo normal até à proporção desejada
    idx_fundo_total = np.where(y == 0)[0]
    idx_fundo_disp = np.setdiff1d(idx_fundo_total, idx_unicos, assume_unique=False)
    n_fundo_alvo = int(n_coracao * prop_fundo)
    n_fundo_ja = int(np.sum(y[idx_unicos] == 0))
    n_fundo_extra = max(0, n_fundo_alvo - n_fundo_ja)

    if len(idx_fundo_disp) > n_fundo_extra:
        idx_extra = rng.choice(idx_fundo_disp, size=n_fundo_extra, replace=False)
    else:
        idx_extra = idx_fundo_disp

    idx_finais = np.concatenate([idx_criticos, idx_extra])
    rng.shuffle(idx_finais)
    return X[idx_finais], y[idx_finais]


# ==========================================
# 1. EXTRAÇÃO DE CARACTERÍSTICAS
# ==========================================
t0 = time.time()
volumes = descobrir_volumes(PASTA_DADOS, max_pacientes=MAX_PACIENTES)
print(f"=== ETAPA 1: {len(volumes)} volumes em '{PASTA_DADOS}' ===")
for i, v in enumerate(volumes, 1):
    print(f"  [{i:2d}/{len(volumes)}] {v['id']}...")
    mri = normalizar_volume(load(v["mri_path"]))
    gt = load(v["gt_path"])
    X, y = extrair_caracteristicas_volume(
        mri, gt,
        sigma_fixo=SIGMA_FIXO,
        num_niveis=NUM_NIVEIS,
        wavelet=WAVELET,
        usar_canny_hough=USAR_CANNY_HOUGH,
        usar_dist_radial=USAR_DIST_RADIAL,
        usar_local_std=USAR_LOCAL_STD,
        usar_dog=USAR_DOG,
        usar_hessiana=USAR_HESSIANA,
    )
    v["X"] = X.astype(np.float32)
    v["y"] = y
    v["mri"] = mri
    v["gt"] = gt
    v["shape"] = mri.shape
    # Calcular fronteiras na mesma ordem fatia-a-fatia de X/y
    mascara_f = np.zeros_like(gt, dtype=bool)
    ids_f_orig = extrair_indices_fronteira(gt)
    mascara_f.ravel()[ids_f_orig] = True
    v["idx_front"] = np.where(np.moveaxis(mascara_f, -1, 0).ravel())[0]

print(f"Extração concluída em {time.time() - t0:.1f} s.")

# ==========================================
# 2. VALIDAÇÃO CRUZADA COMPARATIVA (4 VARIANTES)
# ==========================================
n_splits = min(N_FOLDS, len(volumes))
kf_ext = KFold(n_splits=n_splits, shuffle=True, random_state=42)
resultados = {nome: [] for nome, _, _ in VARIANTES}
prec_rec = {nome: [] for nome, _, _ in VARIANTES}

print(f"\n=== ETAPA 2: {n_splits}-Fold CV (OOF interno: {N_FOLDS_OOF}-fold) ===")
for fold_idx, (idx_tr, idx_te) in enumerate(kf_ext.split(volumes)):
    tf = time.time()
    vols_tr = [volumes[i] for i in idx_tr]
    vols_te = [volumes[i] for i in idx_te]

    # Gera previsões OOF nos volumes de treino UMA ÚNICA VEZ por fold
    oof_preds = {}
    n_oof = min(N_FOLDS_OOF, len(vols_tr))
    kf_oof = KFold(n_splits=n_oof, shuffle=True, random_state=42 + fold_idx)
    for o_idx, (o_tr, o_val) in enumerate(kf_oof.split(vols_tr)):
        Xo_l, yo_l = [], []
        for k in o_tr:
            vk = vols_tr[k]
            xb, yb = balancear_dados_treino(vk["X"], vk["y"], proporcao_fundo=PROPORCAO_FUNDO, random_state=100 * o_idx + k)
            Xo_l.append(xb)
            yo_l.append(yb)
        Xo, yo = subamostrar(np.vstack(Xo_l), np.concatenate(yo_l), MAX_AMOSTRAS_RF, seed=100 * fold_idx + o_idx)
        rf_oof = RandomForestClassifier(n_estimators=80, max_depth=15, n_jobs=-1, random_state=42)
        rf_oof.fit(Xo, yo)
        del Xo_l, yo_l, Xo, yo

        for k in o_val:
            vk = vols_tr[k]
            oof_preds[vk["id"]] = rf_oof.predict(vk["X"])

    # Testa as 4 variantes nos mesmos pacientes de teste
    print(f"\n--- FOLD {fold_idx + 1}/{n_splits} ---")
    preds_plot = {}
    for nome_var, usar_front, usar_erros in VARIANTES:
        Xv_l, yv_l = [], []
        for k, vk in enumerate(vols_tr):
            xb, yb = balancear_volume_variante(
                vk["X"], vk["y"], vk["idx_front"], oof_preds.get(vk["id"]),
                usar_front=usar_front, usar_erros=usar_erros,
                prop_fundo=PROPORCAO_FUNDO, max_frac_erros=MAX_FRAC_ERROS,
                max_frac_front=MAX_FRAC_FRONT, seed=42 + fold_idx * 100 + k,
            )
            Xv_l.append(xb)
            yv_l.append(yb)

        Xv, yv = subamostrar(np.vstack(Xv_l), np.concatenate(yv_l), MAX_AMOSTRAS_RF, seed=42 + fold_idx)
        rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
        rf.fit(Xv, yv)
        del Xv_l, yv_l, Xv, yv

        fold_dscs = []
        for t_i, vt in enumerate(vols_te):
            H, W, Z = vt["shape"]
            vol_p = pos_processar_morfologia(
                np.moveaxis(rf.predict(vt["X"]).reshape((Z, H, W)), 0, -1)
            )
            yp = np.moveaxis(vol_p, -1, 0).ravel()
            d = calcular_dice_score(vt["y"], yp)
            pr = calcular_precision_recall(vt["y"], yp)
            resultados[nome_var].append(d)
            prec_rec[nome_var].append(pr["Media"])
            fold_dscs.append(d["Media"] * 100)
            if t_i == 0 and nome_var in ("1. Base (sem realim.)", "3. Só Erros OOF (FP+conf)"):
                preds_plot[nome_var] = (vol_p, d["Media"])

        print(f"  {nome_var:27s} | DSC Med fold={np.mean(fold_dscs):5.2f}%")

    # Guardar figura comparativa (Base vs. Só Erros OOF) do 1.º paciente do fold
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    vt0 = vols_te[0]
    s = vt0["shape"][2] // 2
    cmap_c = ListedColormap(["blue", "green", "red"])
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(vt0["mri"][:, :, s], cmap="gray")
    axes[0].set_title(f"{vt0['id']} - Original (Fatia {s})")
    axes[1].imshow(vt0["mri"][:, :, s], cmap="gray")
    axes[1].imshow(np.ma.masked_where(vt0["gt"][:, :, s] == 0, vt0["gt"][:, :, s]), cmap=cmap_c, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
    axes[1].set_title("Referência do Médico (GT)")
    for ax_i, chave, tit in [
        (2, "1. Base (sem realim.)",     "1. Base"),
        (3, "3. Só Erros OOF (FP+conf)", "3. Só Erros OOF"),
    ]:
        vp, dsc = preds_plot[chave]
        axes[ax_i].imshow(vt0["mri"][:, :, s], cmap="gray")
        axes[ax_i].imshow(np.ma.masked_where(vp[:, :, s] == 0, vp[:, :, s]), cmap=cmap_c, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
        axes[ax_i].set_title(f"{tit}\nDSC Médio: {dsc*100:.1f}%")
    for ax in axes:
        ax.axis("off")
    plt.suptitle(f"Tarefa II - Fold {fold_idx + 1}: {vt0['id']} (Azul: RV | Verde: MYO | Vermelho: LV)", fontsize=13)
    plt.tight_layout()
    plt.savefig(PASTA_SAIDA / f"fold{fold_idx + 1}_{vt0['id']}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  (Tempo fold: {time.time() - tf:.1f} s)")

# ==========================================
# 3. RESUMO COMPARATIVO
# ==========================================
print("\n" + "=" * 90)
print(f"=== RESUMO TAREFA II NO NOVO PARADIGMA ({len(volumes)} volumes, 5-Fold CV) ===")
print("=" * 90)
for nome_var, _, _ in VARIANTES:
    ds = resultados[nome_var]
    prs = prec_rec[nome_var]
    rv = np.mean([d["RV"] for d in ds]) * 100
    myo = np.mean([d["MYO"] for d in ds]) * 100
    lv = np.mean([d["LV"] for d in ds]) * 100
    med = np.mean([d["Media"] for d in ds]) * 100
    std = np.std([d["Media"] for d in ds]) * 100
    prec = np.mean([p["Precision"] for p in prs]) * 100
    rec = np.mean([p["Recall"] for p in prs]) * 100
    print(
        f"{nome_var:27s} | DSC={med:5.2f}±{std:4.2f}% "
        f"(RV={rv:4.1f}%, MYO={myo:4.1f}%, LV={lv:4.1f}%) | "
        f"Prec={prec:5.2f}% | Rec={rec:5.2f}%"
    )
