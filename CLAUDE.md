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

## Estado do código (commit 72a0808, 25/12/2026; lido, não executado)
- `funcoes.py`: características, balanceamento, morfologia, estágio 2 do RV, histerese
- `hierarquico_rv_cv_50.py`: o mais atual; `reduced_set` (50 pacientes), CV externa por paciente e OOF interno; está com `MAX_PACIENTES = 10` (teste rápido)
- `tarefa1_*` e `tarefa2_*`: ainda só com os 3 pacientes de `mini_ACDC`
- Ensemble RF+SVM: só exploratório (`arquivo_exploracao/`)
- Em falta: ensembles avaliados (III), graph cuts (IV), ROC/AUC, ajuste do limiar, slices para anexo
- Atenção: a grelha de `t_baixo`/`t_alto` é avaliada nos volumes de teste. Escolher limiares por ela é fuga de dados; escolher com o OOF do treino

## Regras de trabalho
- Ler o código existente antes de propor alterações; uma tarefa de cada vez
- Mostrar o plano antes de mudar `funcoes.py`; não alterar `file_io.py` (do docente)
- Nunca inventar resultados: todos os números vêm de uma execução real
- Explicar cada alteração para eu a conseguir defender
- Commits só na minha branch e só quando eu pedir
