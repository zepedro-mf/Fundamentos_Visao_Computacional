import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from funcoes import extrair_slices
import matplotlib.pyplot as plt


def visualizar_slices(lista_fatias, titulo="Visualização das Fatias"):
    num_fatias = len(lista_fatias)
    
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    axes = axes.flatten()
    for i in range(num_fatias):
        axes[i].imshow(lista_fatias[i], cmap="gray")
        axes[i].set_title(f"Fatia {i + 1}")
        axes[i].axis("off")
    plt.suptitle(titulo, fontsize=16)
    plt.tight_layout()
    plt.show()


caminho = "mini_ACDC/patient001/patient001_frame01.nii.gz"
fatias_originais = extrair_slices(caminho)

visualizar_slices(fatias_originais, titulo="Cine-MRI Original (patient001)")
