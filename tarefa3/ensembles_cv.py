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
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import KFold

from file_io import load
from funcoes import (
    normalizar_volume,
    extrair_caracteristicas_volume,
    balancear_dados_treino,
    calcular_dice_score,
    calcular_precision_recall,
    pos_processar_morfologia,
)

# ==========================================
# 0. CONFIGURAÇÃO
# ==========================================
PASTA_DADOS      = "reduced_set"
MAX_PACIENTES    = 10       # Teste rápido (~2-3 min). Muda para None para correr os 40
N_FOLDS          = 5        # 5-Fold CV externa por paciente
N_FOLDS_OOF      = 4        # OOF interno para realimentação de erros (Tarefa II)
MAX_AMOSTRAS_RF  = 200_000

SIGMA_FIXO       = 2.0
NUM_NIVEIS       = 3
WAVELET          = None
USAR_CANNY_HOUGH = True
USAR_DIST_RADIAL = True
USAR_LOCAL_STD   = True
USAR_DOG         = True
USAR_HESSIANA    = True

PROPORCAO_FUNDO  = 2.0
USAR_ERROS_OOF   = True     # Melhor configuração da Tarefa II
MAX_FRAC_ERROS   = 0.25

PASTA_SAIDA      = Path("resultados/tarefa3")
CLASSES          = [0, 1, 2, 3]
NOMES_CLASSES    = {1: "RV", 2: "MYO", 3: "LV"}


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


def balancear_com_erros_oof(X, y, y_pred_oof, prop_fundo=2.0, max_frac_erros=0.25, seed=42):
    rng = np.random.default_rng(seed)
    idx_coracao = np.where(y > 0)[0]
    n_coracao = len(idx_coracao)
    if n_coracao == 0 or y_pred_oof is None:
        return balancear_dados_treino(X, y, proporcao_fundo=prop_fundo, random_state=seed)

    idx_fp = np.where((y == 0) & (y_pred_oof > 0))[0]
    idx_conf = np.where((y > 0) & (y_pred_oof != y))[0]

    partes = [idx_coracao]
    n_max_fp = int(n_coracao * max_frac_erros)
    if len(idx_fp) > n_max_fp:
        idx_fp = rng.choice(idx_fp, size=n_max_fp, replace=False)
    partes.append(idx_fp)

    n_max_conf = int(n_coracao * (max_frac_erros * 0.5))
    if len(idx_conf) > 0 and n_max_conf > 0:
        n_c = min(len(idx_conf), n_max_conf)
        partes.append(rng.choice(idx_conf, size=n_c, replace=False))

    idx_criticos = np.concatenate(partes)
    idx_unicos = np.unique(idx_criticos)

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


def alinhar_proba(modelo, X, classes_alvo=CLASSES):
    p = modelo.predict_proba(X)
    classes_m = list(modelo.classes_)
    out = np.zeros((X.shape[0], len(classes_alvo)), dtype=np.float32)
    for j, c in enumerate(classes_alvo):
        if c in classes_m:
            out[:, j] = p[:, classes_m.index(c)]
    return out


def votacao_maioritaria(preds_lista, pred_empate):
    """Votação maioritária entre 3 previsões (N,); em empate total recorre a pred_empate."""
    empilhado = np.vstack(preds_lista)  # (3, N)
    p0, p1, p2 = empilhado[0], empilhado[1], empilhado[2]
    voto = np.where(
        (p0 == p1) | (p0 == p2), p0,
        np.where(p1 == p2, p1, pred_empate)
    )
    return voto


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

print(f"Extração concluída em {time.time() - t0:.1f} s.")

# ==========================================
# 2. VALIDAÇÃO CRUZADA DOS ENSEMBLES
# ==========================================
nomes_modelos = ["RF", "ExtraTrees", "HistGB", "Ens_Voto", "Ens_Prob"]
res_dsc = {m: [] for m in nomes_modelos}
res_pr  = {m: [] for m in nomes_modelos}

# Acumula uma amostra estratificada para curvas ROC globais leves em memória
roc_y_true = []
roc_probs  = {m: [] for m in ["RF", "ExtraTrees", "HistGB", "Ens_Prob"]}
rng_roc    = np.random.default_rng(42)

n_splits = min(N_FOLDS, len(volumes))
kf_ext = KFold(n_splits=n_splits, shuffle=True, random_state=42)

print(f"\n=== ETAPA 2: {n_splits}-Fold CV (RF + ExtraTrees + HistGB | Erros OOF={USAR_ERROS_OOF}) ===")
for fold_idx, (idx_tr, idx_te) in enumerate(kf_ext.split(volumes)):
    tf = time.time()
    vols_tr = [volumes[i] for i in idx_tr]
    vols_te = [volumes[i] for i in idx_te]

    # Previsões OOF para realimentação de erros (Tarefa II)
    oof_preds = {}
    if USAR_ERROS_OOF:
        n_oof = min(N_FOLDS_OOF, len(vols_tr))
        kf_oof = KFold(n_splits=n_oof, shuffle=True, random_state=42 + fold_idx)
        for o_idx, (o_tr, o_val) in enumerate(kf_oof.split(vols_tr)):
            Xo_l, yo_l = [], []
            for k in o_tr:
                vk = vols_tr[k]
                xb, yb = balancear_dados_treino(
                    vk["X"], vk["y"], proporcao_fundo=PROPORCAO_FUNDO, random_state=100 * o_idx + k
                )
                Xo_l.append(xb)
                yo_l.append(yb)
            Xo, yo = subamostrar(np.vstack(Xo_l), np.concatenate(yo_l), MAX_AMOSTRAS_RF, seed=100 * fold_idx + o_idx)
            rf_oof = RandomForestClassifier(n_estimators=80, max_depth=15, n_jobs=-1, random_state=42)
            rf_oof.fit(Xo, yo)
            del Xo_l, yo_l, Xo, yo
            for k in o_val:
                vk = vols_tr[k]
                oof_preds[vk["id"]] = rf_oof.predict(vk["X"])

    # Monta o conjunto de treino do fold
    Xtr_l, ytr_l = [], []
    for k, vk in enumerate(vols_tr):
        if USAR_ERROS_OOF:
            xb, yb = balancear_com_erros_oof(
                vk["X"], vk["y"], oof_preds.get(vk["id"]),
                prop_fundo=PROPORCAO_FUNDO, max_frac_erros=MAX_FRAC_ERROS,
                seed=42 + fold_idx * 100 + k,
            )
        else:
            xb, yb = balancear_dados_treino(
                vk["X"], vk["y"], proporcao_fundo=PROPORCAO_FUNDO,
                random_state=42 + fold_idx * 100 + k,
            )
        Xtr_l.append(xb)
        ytr_l.append(yb)

    X_tr, y_tr = subamostrar(np.vstack(Xtr_l), np.concatenate(ytr_l), MAX_AMOSTRAS_RF, seed=42 + fold_idx)
    del Xtr_l, ytr_l

    # Treina as 3 topologias clássicas distintas (sem SVM)
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    et = ExtraTreesClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42)
    hgb = HistGradientBoostingClassifier(max_iter=100, max_depth=10, learning_rate=0.08, random_state=42)

    rf.fit(X_tr, y_tr)
    et.fit(X_tr, y_tr)
    hgb.fit(X_tr, y_tr)
    del X_tr, y_tr

    print(f"\n--- FOLD {fold_idx + 1}/{n_splits} ---")
    fold_dsc = {m: [] for m in nomes_modelos}
    for t_i, vt in enumerate(vols_te):
        H, W, Z = vt["shape"]
        p_rf  = alinhar_proba(rf, vt["X"])
        p_et  = alinhar_proba(et, vt["X"])
        p_hgb = alinhar_proba(hgb, vt["X"])
        p_ens = (p_rf + p_et + p_hgb) / 3.0

        pred_rf  = np.argmax(p_rf, axis=1)
        pred_et  = np.argmax(p_et, axis=1)
        pred_hgb = np.argmax(p_hgb, axis=1)
        pred_ens_prob = np.argmax(p_ens, axis=1)
        pred_ens_voto = votacao_maioritaria([pred_rf, pred_et, pred_hgb], pred_ens_prob)

        # Subamostra leve por volume para curvas ROC globais
        n_roc = min(15_000, len(vt["y"]))
        idx_r = rng_roc.choice(len(vt["y"]), size=n_roc, replace=False)
        roc_y_true.append(vt["y"][idx_r])
        roc_probs["RF"].append(p_rf[idx_r])
        roc_probs["ExtraTrees"].append(p_et[idx_r])
        roc_probs["HistGB"].append(p_hgb[idx_r])
        roc_probs["Ens_Prob"].append(p_ens[idx_r])

        previsoes = {
            "RF": pred_rf,
            "ExtraTrees": pred_et,
            "HistGB": pred_hgb,
            "Ens_Voto": pred_ens_voto,
            "Ens_Prob": pred_ens_prob,
        }
        vols_plot = {}
        dsc_plot = {}
        for nome_m, yp_raw in previsoes.items():
            vol_p = pos_processar_morfologia(np.moveaxis(yp_raw.reshape((Z, H, W)), 0, -1))
            yp = np.moveaxis(vol_p, -1, 0).ravel()
            d = calcular_dice_score(vt["y"], yp)
            pr = calcular_precision_recall(vt["y"], yp)
            res_dsc[nome_m].append(d)
            res_pr[nome_m].append(pr["Media"])
            fold_dsc[nome_m].append(d["Media"] * 100)
            if t_i == 0 and nome_m in ("RF", "HistGB", "Ens_Prob"):
                vols_plot[nome_m] = vol_p
                dsc_plot[nome_m] = d["Media"]

        # Guardar figura comparativa do 1.º paciente do fold
        if t_i == 0:
            PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
            s = Z // 2
            cmap_c = ListedColormap(["blue", "green", "red"])
            fig, axes = plt.subplots(1, 5, figsize=(24, 5))
            axes[0].imshow(vt["mri"][:, :, s], cmap="gray")
            axes[0].set_title(f"{vt['id']} - Original (Fatia {s})")
            axes[1].imshow(vt["mri"][:, :, s], cmap="gray")
            axes[1].imshow(np.ma.masked_where(vt["gt"][:, :, s] == 0, vt["gt"][:, :, s]), cmap=cmap_c, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
            axes[1].set_title("Referência (GT)")
            for ax_i, chave in [(2, "RF"), (3, "HistGB"), (4, "Ens_Prob")]:
                vp = vols_plot[chave]
                axes[ax_i].imshow(vt["mri"][:, :, s], cmap="gray")
                axes[ax_i].imshow(np.ma.masked_where(vp[:, :, s] == 0, vp[:, :, s]), cmap=cmap_c, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
                axes[ax_i].set_title(f"{chave}\nDSC Médio: {dsc_plot[chave]*100:.1f}%")
            for ax in axes:
                ax.axis("off")
            plt.suptitle(f"Tarefa III - Fold {fold_idx + 1}: {vt['id']} (Azul: RV | Verde: MYO | Vermelho: LV)", fontsize=13)
            plt.tight_layout()
            plt.savefig(PASTA_SAIDA / f"fold{fold_idx + 1}_{vt['id']}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    for nome_m in nomes_modelos:
        print(f"  {nome_m:11s} | DSC Med fold={np.mean(fold_dsc[nome_m]):5.2f}%")
    print(f"  (Tempo fold: {time.time() - tf:.1f} s)")

# ==========================================
# 3. RESUMO FINAL + CURVAS ROC / AUC
# ==========================================
print("\n" + "=" * 88)
print(f"=== RESUMO TAREFA III - ENSEMBLES ({len(volumes)} volumes, 5-Fold CV) ===")
print("=" * 88)
melhor_ind = None
melhor_ind_dsc = -1.0

for nome_m in nomes_modelos:
    ds = res_dsc[nome_m]
    prs = res_pr[nome_m]
    rv = np.mean([d["RV"] for d in ds]) * 100
    myo = np.mean([d["MYO"] for d in ds]) * 100
    lv = np.mean([d["LV"] for d in ds]) * 100
    med = np.mean([d["Media"] for d in ds]) * 100
    std = np.std([d["Media"] for d in ds]) * 100
    prec = np.mean([p["Precision"] for p in prs]) * 100
    rec = np.mean([p["Recall"] for p in prs]) * 100
    print(
        f"{nome_m:11s} | DSC={med:5.2f}±{std:4.2f}% "
        f"(RV={rv:4.1f}%, MYO={myo:4.1f}%, LV={lv:4.1f}%) | "
        f"Prec={prec:5.2f}% | Rec={rec:5.2f}%"
    )
    if nome_m in ("RF", "ExtraTrees", "HistGB") and med > melhor_ind_dsc:
        melhor_ind_dsc = med
        melhor_ind = nome_m

# Guardar curvas ROC comparando o melhor modelo individual vs. Ens_Prob
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
y_all = np.concatenate(roc_y_true)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

print("\n=== AUC (One-vs-Rest) ===")
for ax, (cls_id, cls_nome) in zip(axes, NOMES_CLASSES.items()):
    y_bin = (y_all == cls_id).astype(int)
    for nome_m, cor, ls in [
        (melhor_ind, "steelblue", "--"),
        ("Ens_Prob", "crimson", "-"),
    ]:
        probs_all = np.vstack(roc_probs[nome_m])[:, cls_id]
        fpr, tpr, _ = roc_curve(y_bin, probs_all)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=cor, linestyle=ls, linewidth=2, label=f"{nome_m} (AUC={roc_auc:.4f})")
        print(f"  {cls_nome:3s} | {nome_m:11s}: AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set_title(f"Curva ROC - {cls_nome}")
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)

plt.suptitle(f"Curvas ROC: Melhor Modelo Individual ({melhor_ind}) vs. Ensemble (Ens_Prob)", fontsize=14)
plt.tight_layout()
roc_path = PASTA_SAIDA / "roc_ensemble.png"
plt.savefig(roc_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nCurvas ROC guardadas em: {roc_path}")
