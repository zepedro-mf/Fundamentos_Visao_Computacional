import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
from file_io import load
from funcoes import normalizar_volume, extrair_intensidades_por_regiao

def plot_comparacao_pacientes(pacientes):
    """
    Gera uma grelha comparativa de histogramas (N pacientes x 2 colunas).
    Coluna 0: Regiões Internas (RV, MYO, LV)
    Coluna 1: Coração Total vs. Fundo
    """
    n_pacientes = len(pacientes)
    
    fig, axes = plt.subplots(n_pacientes, 2, figsize=(15, 5 * n_pacientes), sharex=True)
    
    for i, p in enumerate(pacientes):
        mri = load(p["mri"])
        gt  = load(p["gt"])
        mri_norm = normalizar_volume(mri)
        dados = extrair_intensidades_por_regiao(mri_norm, gt)
        
        ax_regioes = axes[i, 0]
        ax_total   = axes[i, 1]
    
        ax_regioes.hist(dados["MYO"], bins=256, range=(0, 256), density=True, 
                        alpha=0.5, color="green", label="MYO")
        ax_regioes.hist(dados["LV"], bins=256, range=(0, 256), density=True, 
                        alpha=0.5, color="red", label="LV")
        ax_regioes.hist(dados["RV"], bins=256, range=(0, 256), density=True, 
                        alpha=0.5, color="blue", label="RV")
        
        ax_regioes.set_title(f"{p['nome']} - Regiões Internas", fontsize=11)
        ax_regioes.set_ylabel("Densidade (PDF)")
        ax_regioes.legend(loc="upper right")
        ax_regioes.grid(True, linestyle="--", alpha=0.4)
        
        ax_total.hist(dados["Coracao_Total"], bins=256, range=(0, 256), density=True, 
                      alpha=0.6, color="purple", label="Coração Total")
        ax_total.hist(dados["Fundo"], bins=256, range=(0, 256), density=True, 
                      alpha=0.4, color="gray", label="Fundo")
        
        ax_total.set_title(f"{p['nome']} - Coração vs. Fundo", fontsize=11)
        ax_total.legend(loc="upper right")
        ax_total.grid(True, linestyle="--", alpha=0.4)
        
        if i == n_pacientes - 1:
            ax_regioes.set_xlabel("Nível de Intensidade [0 - 255]")
            ax_total.set_xlabel("Nível de Intensidade [0 - 255]")

    fig.subplots_adjust(top=0.93, hspace=0.35)
    plt.savefig("comparacao_pacientes.png", dpi=150, bbox_inches="tight")
    plt.show()


pacientes = [
    {
        "nome": "Patient 001",
        "mri": "mini_ACDC/patient001/patient001_frame01.nii.gz",
        "gt":  "mini_ACDC/patient001/patient001_frame01_gt.nii.gz"
    },
    {
        "nome": "Patient 004",
        "mri": "mini_ACDC/patient004/patient004_frame01.nii.gz",
        "gt":  "mini_ACDC/patient004/patient004_frame01_gt.nii.gz"
    },
    {
        "nome": "Patient 005",
        "mri": "mini_ACDC/patient005/patient005_frame01.nii.gz",
        "gt":  "mini_ACDC/patient005/patient005_frame01_gt.nii.gz"
    }
]

plot_comparacao_pacientes(pacientes)