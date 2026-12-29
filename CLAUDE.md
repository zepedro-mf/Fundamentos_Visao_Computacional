# Segmentação cardíaca em RM (mini_ACDC) - UC Fundamentos de Visão Computacional

## Papel
Sou a Pessoa A (FVC), na branch `feature/fvc-tarefas-avancadas`.
A colega é a Pessoa B (LIEM I: wavelets SWT e SVM, branch `feature/liem-wavelets-svm`). Não mexer no trabalho dela.

## Enunciado (FVC)
- I: intensidade, média local, gradiente e laplaciano multiescala; RF com validação cruzada
- II: realimentação de erros e amostras de fronteira
- III: ensembles (topologias, estratégias, validação cruzada)
- IV: graph cuts com MRF sobre classificadores e ensembles
- Métricas: DSC, Recall, Precision, AUC, por imagem de teste; ROC e AUC do melhor modelo individual e do ensemble (também em anexo); piores e melhores slices em anexo
- Objetivo geral do enunciado: inclui também ajuste do limiar de decisão
- Estudo teórico: só métodos clássicos, sem Deep Learning
- Relatório: máx. 12 páginas, sem índice; anexo e referências não contam

## Indicações do docente
Sem decimação espacial; pirâmide gaussiana em cascata com sigma fixo; sem wavelets em FVC; sem posição absoluta (x, y) como feature.

## Estado do código (28/12/2026)
- Mapa das pastas no `README.md`: `tarefa1/` a `tarefa4/`, `resultados/tarefaN/`; versões antigas em `arquivo_exploracao/`
- `avaliacao.py`: base comum (40 pacientes com GT dos 50, duas fases, folds por paciente, métricas, CSV). Usar em todas as tarefas
- Tarefa 1 revista e avaliada: localização por movimento + Hough, cascata até sigma 8, posição relativa ao coração (`resultados/tarefa1/`)
- Tarefa 2 avaliada com a nova base (`resultados/tarefa2/`): 1000 erros por volume piora, 500 é neutro a ligeiramente positivo, fronteiras não mudam; `ambas` (500 + 500) é a melhor, por pouco e sem prova estatística forte. Usar `ambas` na tarefa 3
- Tarefa 3 avaliada (`resultados/tarefa3/`): melhor individual HGB 74,5%, melhor ensemble stacking 76,1% de DSC médio. Falta só passar `hierarquico_rv_cv.py` para a nova base (opcional)
- Tarefa 4 avaliada (`resultados/tarefa4/`): Potts é a melhor variante; stacking + Potts dá 77,4% de DSC médio, o melhor sistema
- Limiar ajustado em `tarefa1/ajuste_limiar.py` (pesos por estrutura escolhidos em OOF; morfologia sem fecho). Reutilizar `avaliacao.escolher_pesos` e `decidir`
- Figuras das melhores e piores fatias em `resultados/tarefa4/`; o ponto fraco é o ápex, sobretudo o RV (`dsc_fatias.csv`)
- Contexto (fase, movimento, fatias vizinhas) testado só com RF em `tarefa1/contexto_cv.py`: em separado não ajuda; as três juntas dão +0,9 pontos (p = 0,057) e não reduzem o RV inventado. Não adotado
- Estudo teórico escrito em `estudo_teorico/main.tex` (8 páginas); guia de estudo para a defesa em `GUIA_DEFESA.md`
- Relatório escrito em `relatorio/main.tex` (compilar com pdflatex + bibtex). Em falta: dados da capa, logótipos em `relatorio/Fotos template/` e revisão
- Atenção: em `tarefa3/hierarquico_rv_cv.py`, a grelha de `t_baixo`/`t_alto` é avaliada nos volumes de teste. Escolher limiares por ela é fuga de dados; escolher com o OOF do treino

## Regras de trabalho
- Ler o código existente antes de propor alterações; uma tarefa de cada vez
- Mostrar o plano antes de mudar `funcoes.py`; não alterar `file_io.py` (do docente)
- Nunca inventar resultados: todos os números vêm de uma execução real
- Explicar cada alteração para eu a conseguir defender
- Commits só na minha branch e só quando eu pedir
