# Segmentação cardíaca em RM (ACDC reduzido) - FVC

Correr os scripts a partir de qualquer pasta, por exemplo `python tarefa1/validacao_cruzada_rf.py`.

| Pasta / ficheiro | Conteúdo |
|---|---|
| `funcoes.py` | Funções partilhadas: características, localização do coração, balanceamento, morfologia, estágio 2 do RV |
| `avaliacao.py` | Base comum: 40 pacientes com GT, diástole e sístole, folds por paciente, métricas (DSC, Recall, Precision, AUC), CSV |
| `file_io.py` | Leitura e escrita de imagens (do docente, não alterar) |
| `tarefa1/localizacao_coracao.py` | Erro de localização: Hough original vs. movimento + Hough |
| `tarefa1/ablacao_caracteristicas.py` | Quanto vale cada grupo de características (`--escalas`: cada tipo e cada escala sozinhos) |
| `tarefa1/validacao_cruzada_rf.py` | Random Forest com validação cruzada (`--antigas` para as características originais) |
| `tarefa1/ajuste_limiar.py` | Limiar de decisão e morfologia, escolhidos só com previsões OOF do treino |
| `tarefa1/contexto_cv.py` | Teste de características de contexto (fase, movimento, fatias vizinhas); não adotadas |
| `tarefa2/realimentacao_cv.py` | Realimentação de erros e amostras de fronteira: base, controlo aleatório, fronteiras, erros, ambas |
| `tarefa3/ensembles_cv.py` | RF, ExtraTrees e gradient boosting; votação, média, média pesada e stacking |
| `tarefa3/curvas_roc.py` | Figura ROC do melhor modelo individual e do melhor ensemble |
| `tarefa3/hierarquico_rv_cv.py` | Topologia em cascata: 2.º classificador especialista no RV, com histerese |
| `tarefa4/mrf.py` | Energia do MRF e minimização por alpha-expansion (testes em `testar_mrf.py`) |
| `tarefa4/graph_cuts_cv.py` | Graph cuts sobre o gradient boosting e o stacking |
| `tarefa4/guardar_segmentacoes.py` | Guarda as segmentações de teste do melhor sistema |
| `tarefa4/analise_erros.py` | Quanto pesa cada tipo de erro no DSC do melhor sistema |
| `tarefa4/figuras_fatias.py` | Figuras das melhores e piores fatias; DSC da base ao ápex |
| `resultados/tarefaN/` | Resultados gerados pelos scripts (CSV) |
| `arquivo_exploracao/` | Visualizações e versões antigas (3 pacientes); não usar para resultados |
| `relatorio/` | Relatório em LaTeX (`main.tex`) e PDF compilado; `gerar_figuras.py` cria as figuras e as tabelas do anexo |
| `estudo_teorico/` | Estudo teórico em LaTeX (métodos clássicos); `limiarizacao_otsu.py` mede o Otsu no LV |
| `GUIA_DEFESA.md` | Explicação de cada script e função, e perguntas prováveis na defesa |
| `reduced_set/`, `mini_ACDC/` | Dados |

O `tarefa3/hierarquico_rv_cv.py` ainda usa as características originais e só a diástole.

Dependências: `numpy scipy pandas scikit-learn scikit-image opencv-python nibabel matplotlib PyWavelets joblib`
Opcional: `PyMaxflow` (graph cuts mais rápidos; sem ele usa-se o `scipy`).
