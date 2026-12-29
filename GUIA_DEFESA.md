# Guia de defesa do projeto (FVC)

Documento para estudar. Explica o que cada script e cada função faz, porquê, e o que responder se perguntarem.

**Como ler:** as secções 1 a 3 dão a visão geral. As secções 4 a 9 são o código, ficheiro a ficheiro. A secção 10 tem as perguntas prováveis. Se tiveres pouco tempo, lê a 1, a 2 e a 10.

---

## 1. O projeto num minuto

Recebemos uma ressonância do coração e dizemos, **píxel a píxel**, se é fundo (0), ventrículo direito RV (1), miocárdio MYO (2) ou ventrículo esquerdo LV (3).

```
imagem (diástole + sístole)
  → ajustar o contraste e encontrar o coração          funcoes.py
  → descrever cada píxel com 20 números                 funcoes.py       Tarefa I
  → treinar com mais exemplos difíceis                  tarefa2/         Tarefa II
  → 3 modelos dão probabilidades; o stacking junta-as   tarefa3/         Tarefa III
  → limiar: quão certo é preciso estar                  avaliacao.py     Tarefa I
  → graph cuts: ter em conta os vizinhos                tarefa4/         Tarefa IV
  → morfologia: limpar o que sobra                      funcoes.py
  → comparar com a referência (DSC, Recall, ...)        avaliacao.py
```

| Passo | DSC médio |
|---|---|
| Versão inicial | 41,8% |
| + localização e características novas | 67,1% |
| + limiar e morfologia ajustados | 73,3% |
| + erros e fronteiras no treino | 74,3% |
| + stacking | 76,1% |
| + graph cuts (Potts) | **77,4%** |

Final por estrutura: RV 70,6%, MYO 77,3%, LV 84,2%.

**A frase a decorar:** *"O maior ganho veio de saber onde está o coração, não de trocar de classificador."*

---

## 2. Seis ideias que tens de saber explicar

**DSC (Dice).** Mede a sobreposição entre a nossa máscara e a verdadeira: `2 × comuns / (nossos + verdadeiros)`. 100% é igual, 0% é não se tocarem.

**Recall e Precision.** Recall: do que era coração, quanto apanhei? Precision: do que chamei coração, quanto era mesmo?

**AUC.** Probabilidade de o modelo dar uma pontuação maior a um píxel da estrutura do que a um que não é. É quase 100% em todos os nossos modelos, porque quase toda a imagem é fundo fácil. Por isso comparamos com o DSC.

**Fold e fuga de dados.** Os 40 pacientes dividem-se em 5 grupos. Treina-se com 32, testa-se nos outros 8, e roda-se até todos terem sido testados uma vez. A divisão é **por paciente**: fatias do mesmo coração são quase iguais, e se umas estivessem no treino e outras no teste, o modelo estaria a "copiar".

**OOF (out-of-fold).** Há escolhas a fazer: limiares, erros a realimentar, λ. Não se podem fazer no teste (seria batota) nem nas previsões do modelo sobre o próprio treino (ele quase não erra aí). Solução: dentro dos 32 de treino, fazem-se mais 4 grupos. Treina-se em 24 e prevê-se nos outros 8, rodando. Fica-se com previsões honestas para os 32, sem tocar no teste.

**Limiar (pesos).** O treino tem 1 píxel de coração por 2 de fundo, mas nas imagens o coração é só cerca de 4%. O modelo fica a achar que há mais coração do que há. Corrige-se multiplicando cada probabilidade por um peso antes de escolher a maior. Peso baixo no RV quer dizer "só aceito RV se estiveres muito seguro".

---

## 3. Como os dados andam no código

| Nome | O que é | Exemplo real (`patient021`, diástole) |
|---|---|---|
| `mri` | volume com contraste ajustado, `(H, W, fatias)` | `(240, 256, 10)` |
| `gt` | segmentação de referência, mesmo tamanho, valores 0 a 3 | |
| `X` | uma linha por píxel, uma coluna por característica | `(614400, 20)` |
| `y` | a classe certa de cada linha de `X` | 614400 valores |
| `proba` | probabilidade de cada classe, por píxel | `(614400, 4)` |

240 × 256 × 10 = 614 400 píxeis. Destes, só 3,4% são coração. Para treino tiram-se 3198 (2132 de fundo, 332 RV, 456 MYO, 278 LV).

**Cuidado com a ordem.** `X` está empilhado **fatia a fatia**, mas `gt` tem a fatia na última dimensão. Por isso aparece tantas vezes `np.moveaxis(gt, -1, 0).ravel()`: põe as fatias primeiro, para as linhas baterem certo. `para_volume` faz o caminho inverso.

**Padrão de todos os scripts de validação:**
1. preparar os pacientes uma vez (características dos píxeis necessários);
2. para cada um dos 5 folds: fazer as escolhas em OOF, treinar o modelo final, testar nos 8 pacientes;
3. juntar tudo, fazer médias, comparar com o teste de Wilcoxon e guardar os CSV.

`joblib.Parallel` serve só para tratar vários pacientes ao mesmo tempo. Não muda resultados. As sementes (`random_state=42`, etc.) fazem com que correr de novo dê o mesmo.

---

## 4. `funcoes.py`: as peças

### 4.1 Usadas no sistema final

**`normalizar_volume_percentis(volume, p_baixo=1, p_alto=99)`**
Ajuste automático de contraste modificado, dado nas aulas. O percentil 1 passa a 0, o 99 passa a 255, e o que está fora fica saturado. *Porquê:* com o mínimo e o máximo, bastavam uns píxeis de gordura muito brilhantes para o coração ficar todo comprimido em tons escuros.

**`_fatias_centrais(num_fatias)`**
Tira cerca de 20% das fatias em cada ponta. Na base e no ápex o LV não é um círculo bonito e atrapalharia a localização.

**`centro_movimento(mri_a, mri_b, espacamento_mm, ...)`**
Primeira estimativa do centro do coração:
1. subtrai sístole de diástole, em valor absoluto: o que mexe fica claro;
2. faz a média das fatias centrais, suaviza e tira a mediana (o ruído de fundo);
3. ignora 15% nas margens e procura a zona com mais movimento à escala de um coração;
4. calcula o centro de massa do movimento à volta desse ponto, move-se para lá e repete até parar.

Não usa a referência.

**`detetar_bordas_canny(fatia, ...)`**
Suaviza com gaussiana (σ = 1,5) e aplica o Canny do OpenCV, com limiares 30 e 90. Os quatro passos do Canny: suavizar e calcular o gradiente, manter só os máximos na direção do gradiente, dois limiares, e ligar bordas fracas às fortes (histerese).

**`localizar_coracao(mri_a, mri_b, espacamento_mm, ...)`**
A função mais importante do projeto. Devolve `(cy, cx, raio)`:
1. pede a estimativa a `centro_movimento`;
2. aplica Canny e Hough circular às fatias centrais das **duas** fases, com raios de 14 a 36 mm, e soma os votos;
3. multiplica os votos por uma gaussiana (σ = 25 mm) centrada no movimento: círculos longe do coração perdem;
4. multiplica pelo contraste entre o interior do círculo (sangue, claro) e um anel à volta (miocárdio, escuro);
5. escolhe o círculo com maior pontuação.

O filtro do passo 4 é um *kernel* que faz "média de dentro menos média do anel", aplicado a toda a imagem de uma vez.

*Resultado:* erro mediano 4,1 mm, máximo 13,8 mm. A versão antiga falhava por mais de 30 mm em 6 de 40 pacientes na diástole e 17 de 40 na sístole.

**`extrair_caracteristicas_multiescala(mri_norm, centro, espacamento_mm, ...)`**
Transforma cada píxel em 20 números:

| Característica | N.º | O que diz | Como |
|---|---|---|---|
| intensidade | 1 | claro ou escuro | valor do píxel |
| `gauss_s1/2/4/8` | 4 | média à volta | filtro gaussiano |
| `grad_s1/2/4/8` | 4 | há aqui um contorno? | módulo do Sobel |
| `lap_s1/2/4/8` | 4 | ponto claro no escuro ou o contrário | laplaciano |
| `std_local` | 1 | zona lisa ou com textura | desvio padrão em 5×5 |
| `hess_l1`, `hess_l2` | 2 | mancha redonda ou parede alongada | valores próprios da hessiana (σ = 2) |
| `dist` | 1 | distância ao centro do coração, em mm | |
| `dx`, `dy` | 2 | para que lado do centro | distingue o RV do LV |
| `z` | 1 | 0 na base, 1 no ápex | |

*A cascata:* aplica-se repetidamente uma gaussiana de σ = 1. As variâncias somam-se, logo `n` passagens dão σ = √n. Guardando após 1, 4, 16 e 64 passagens obtém-se σ = 1, 2, 4, 8. Confirmado: 64 passagens diferem de um filtro direto com σ = 8 no máximo 0,01 em 255 (longe das margens).

*Sem decimação:* a pirâmide gaussiana normal reduz a imagem a metade em cada nível. Aqui não, porque cada píxel precisa dos seus próprios valores em todas as escalas.

*Desvio padrão sem ciclos:* usa `média(I²) − média(I)²`, com dois filtros de média.

**`pos_processar_morfologia(vol_pred, ...)`**
Limpeza final. No sistema usa-se sempre com `usar_fecho=False`:
1. em cada fatia e classe, preenche buracos no LV e no RV (não no MYO: o buraco do anel é o LV!);
2. remove manchas com menos de 20 píxeis;
3. trata o LV primeiro, depois MYO, depois RV: se houver conflito, ganha o LV;
4. em 3D, mantém só o maior aglomerado. Antes dilata um pouco (raio 4), para que pedaços próximos contem como um só. A dilatação só serve para decidir quem fica; não engorda a segmentação.

**`_disco_estruturante(raio)`**
Cria o elemento estruturante circular usado acima.

### 4.2 Versão antiga, mantida para comparar

Servem a linha "versão inicial" (41,8%) e o script `validacao_cruzada_rf.py --antigas`.

| Função | O que faz | O que a substituiu |
|---|---|---|
| `normalizar_volume` | mínimo → 0, máximo → 255 | `normalizar_volume_percentis` |
| `detetar_circulo_hough_volume` | Canny + Hough com raios em píxeis, sem usar movimento | `localizar_coracao` |
| `gerar_mapa_prior_hough` | mapa gaussiano à volta do círculo | `dist`, `dx`, `dy` |
| `gerar_mapa_distancia_radial_hough` | distância ao centro a dividir pelo raio | `dist` em mm |
| `extrair_caracteristicas_completas` | características de **uma fatia** (com opção de SWT e DoG) | `extrair_caracteristicas_multiescala` |
| `extrair_caracteristicas_volume` | chama a anterior para todas as fatias e empilha | idem |
| `gerar_nomes_caracteristicas` | nomes das colunas antigas | a função nova já devolve os nomes |

A opção de wavelet existe nesta função, mas em FVC está sempre desligada (`wavelet=None`). As wavelets são da parte de LIEM I.

### 4.3 Exploração e versões anteriores

| Função | O que faz |
|---|---|
| `extrair_slices` | separa o volume numa lista de fatias rodadas, para ver |
| `extrair_intensidades_por_regiao` | junta os píxeis por estrutura, para histogramas |
| `visualizar_todas_caracteristicas` | desenha cada característica como imagem |
| `balancear_dados_treino` | todo o coração + o dobro de fundo (agora: `amostrar_treino`) |
| `extrair_indices_fronteira` | píxeis de coração na fronteira (agora: `mascara_fronteiras`) |
| `balancear_com_realimentacao` | realimentação antiga (agora: `realimentacao_cv.py`) |
| `calcular_dice_score`, `calcular_precision_recall` | métricas antigas (agora: `metricas_segmentacao`) |
| `mascara_bounding_box_2d`, `aplicar_bounding_box_hough` | apagavam tudo fora de uma caixa à volta do coração |

*Porque mudou a realimentação:* a antiga procurava os erros no próprio treino, onde a RF quase não erra. A nova usa previsões OOF.

### 4.4 Modelo hierárquico para o RV (não entra no sistema final)

Só são usadas por `tarefa3/hierarquico_rv_cv.py`. Ideia: um primeiro modelo encontra o LV e o MYO, e um segundo, especialista, procura o RV encostado a eles.

| Função | O que faz |
|---|---|
| `extrair_features_estagio2_rv` | distância ao anel (MYO+LV), intensidade a dividir pela do sangue do LV, e se está dentro do anel |
| `balancear_rv_banda` | treino do 2.º modelo com mais exemplos junto ao anel |
| `probabilidade_para_volume` | vetor de P(RV) → volume |
| `distancia_ao_anel_volume` | distância de cada píxel ao anel, por fatia |
| `calcular_dist_max_rv` | distância máxima plausível do RV ao anel, aprendida no treino |
| `_rotular` | separa os componentes ligados |
| `histerese_rv` | dois limiares, como no Canny: píxeis muito prováveis são sementes, e os intermédios só ficam se ligados a uma |
| `compor_com_rv` | junta o RV novo ao LV e MYO do 1.º modelo |
| `_metricas_rv`, `avaliar_grelha_histerese` | medem vários pares de limiares |

*Se perguntarem porque não entra:* foi uma experiência com as características antigas e só na diástole. Não foi repetida com a avaliação nova, por isso não há números comparáveis e não se tiram conclusões.

---

## 5. `avaliacao.py`: a base comum

Existe para todas as tarefas usarem os mesmos dados, folds e métricas. Sem isto, os números não seriam comparáveis.

**`descobrir_pacientes()`**: lista os pacientes com segmentação de referência nas duas fases: 40 dos 50.

**`carregar_paciente(pac)`**: lê as duas fases, ajusta o contraste, localiza o coração (um centro para as duas) e devolve dois dicionários com tudo. O tamanho do píxel vem do cabeçalho do ficheiro.

**`obter_folds(pacientes)`**: os 5 grupos, por paciente, sempre iguais (semente 42).

**`amostrar_treino(y, n_amostras, proporcao_fundo=2)`**: sorteia píxeis de treino de um volume, 1 de coração para 2 de fundo. Todos os volumes dão o mesmo número, para um coração grande não pesar mais.

**`para_volume(vetor, shape)`**: lista de píxeis → volume.

**`decidir(proba, pesos)`**: `argmax(peso × probabilidade)`. É aqui que o limiar atua.
> Exemplo: P(fundo) = 0,35 e P(RV) = 0,45. Sem pesos dá RV. Com peso 0,3 no RV: 0,45 × 0,3 = 0,135 < 0,35, dá fundo.

**`_dsc_medio(amostras, pesos)`**: DSC médio para um conjunto de pesos. Usa uma tabela 4×4 (matriz de confusão) porque é rápido, e isto corre centenas de vezes.

**`escolher_pesos(amostras, ...)`**: procura os melhores pesos. Primeiro um igual para as três estruturas, depois ajusta um de cada vez até deixar de melhorar. **Só recebe previsões OOF do treino.**

**`metricas_segmentacao(gt, pred, proba)`**: DSC, Recall, Precision e AUC por estrutura, e a média. Se a estrutura não existe na referência mas foi prevista, o DSC é 0. Se não existe em nenhuma das duas, fica vazio e não conta.

**`avaliar_volume(...)`**: aplica a anterior ao volume inteiro e a cada fatia. O DSC principal é o do **volume**, não a média das fatias.

**`resumir(tabela)`**: médias e desvios por fase. **`guardar_csv(...)`**: grava em `resultados/tarefaN/`.

**`file_io.py`** (do docente, não alterado): `load` lê a imagem para um array, com o cabeçalho se for pedido. `dump` grava.

---

## 6. Tarefa I (`tarefa1/`)

### `localizacao_coracao.py`: o coração está a ser bem encontrado?
- `erros_paciente`: distância, em mm, entre o centro estimado e o centro real do LV, para o método antigo, só movimento, e movimento + Hough. É o único sítio onde a referência se cruza com a localização, e só para medir.

### `ablacao_caracteristicas.py`: quanto vale cada característica?
Treina a mesma RF com conjuntos diferentes de colunas. É mais leve (60 árvores, 15% dos píxeis), por isso serve para comparar e não para números finais.
- `amostras_paciente`: calcula todas as características (novas, antigas e x, y absolutos) nos píxeis sorteados.
- `configuracoes`: a lista de conjuntos a testar.
- `configuracoes_tipos_escalas`: com `--escalas`, testa cada tipo e cada escala em separado.
- `avaliar`: validação cruzada para um conjunto de colunas.

*A tirar daqui:* só aparência 21,6%; + distância 60,8%; + dx, dy 64,2%; + z 67,2%. Com x, y absolutos em vez dos relativos: 57,4%.

### `validacao_cruzada_rf.py`: a RF com 5 folds
100 árvores, profundidade 15, 3200 píxeis por volume.
- `caracteristicas`: escolhe entre as novas e as `--antigas`.
- `amostras_treino_paciente`: as amostras de um paciente.
- `testar_paciente`: prevê todos os píxeis, limpa e mede.

### `ajuste_limiar.py`: limiar e morfologia
Compara quatro regras: sem ajuste, correção pelas proporções, um limiar comum e um por estrutura.
- `treinar`: treina a RF com os pacientes indicados.
- `aplicar_morfologia`: aplica uma das quatro opções de limpeza.
- `prever_oof`: previsões honestas nos pacientes de validação.
- `dsc_morfologias`: qual das limpezas dá melhor DSC em OOF.
- `testar`: mede tudo nos pacientes de teste.

*Resultado:* 67,1% → 73,3%. Os pesos ficaram entre 0,19 e 0,38, e a limpeza escolhida nos 5 folds foi sempre a mesma: buracos + maior aglomerado, sem fecho.

### `contexto_cv.py`: teste que não foi adotado
Dá à RF mais 8 colunas: fase, movimento e fatias vizinhas.
- `contexto`: calcula as 8 colunas. `volumes_com_caracteristicas`: junta-as às 20.
- `preparar_paciente`, `treinar`, `amostras_oof`, `testar_paciente`: o padrão habitual.

*Resultado:* +0,9 pontos com p = 0,057, e o RV inventado não diminuiu. Não compensa.

---

## 7. Tarefa II (`tarefa2/realimentacao_cv.py`)

Pergunta: o modelo melhora se treinar mais com o que errou?

- `mascara_fronteiras`: um píxel é fronteira se o máximo e o mínimo dos vizinhos são diferentes (dilatação ≠ erosão, o gradiente morfológico).
- `caracteristicas`: as 20 características, sem os nomes.
- `preparar_paciente`: guarda quatro grupos de píxeis por volume: base (3200), aleatórios (1000), fronteiras (1000) e a **reserva**, 30% do volume, onde se procuram os erros.
- `amostras_variante`: monta o treino de cada variante.
- `treinar`: a RF.
- `prever_oof`: previsões OOF na reserva. Usa 50 árvores para ser mais rápido.
- `pesos_de`: escolhe o limiar. Cada variante tem o seu, porque juntar amostras muda as proporções.
- `testar_paciente`: mede todas as variantes nos mesmos pacientes.
- `comparar`: diferença por paciente e teste de **Wilcoxon emparelhado**. Emparelhado porque são os mesmos pacientes nos dois métodos. Wilcoxon porque não exige que as diferenças sigam uma distribuição normal.

Com `--doses` corre só 500 erros e só 500 fronteiras.

*Resultado:* base 73,3; 1000 erros 70,9 (piora); 500 erros 73,8; 500 + 500 dá **74,3** (p = 0,017). Os 1000 aleatórios são o **controlo**: se melhorassem, o ganho vinha de ter mais dados e não de serem erros. Ficaram iguais à base.

---

## 8. Tarefa III (`tarefa3/`)

### `ensembles_cv.py`: três modelos e quatro formas de os juntar

| Modelo | Ideia numa frase |
|---|---|
| Random Forest (RF) | muitas árvores independentes, cada uma com dados sorteados |
| ExtraTrees (ET) | igual, mas os cortes também são sorteados: árvores mais diferentes |
| Gradient boosting (HGB) | árvores em fila, cada uma corrige as anteriores |

- `criar_modelo`: cria um dos três.
- `conjunto_treino`: junta as amostras (variante 500 + 500 da tarefa II).
- `prever_oof_modelos`: previsões OOF dos três.
- `entrada_stacking`: põe as 4 probabilidades dos 3 modelos lado a lado (12 colunas), em logaritmo.
- `treinar_stacking`: treina uma **regressão logística** com essas 12 colunas. Aprende em quem confiar para cada classe.
- `combinar`: aplica uma combinação, seja uma média (com pesos) ou o stacking.
- `melhor_dsc_global`: DSC de uma média pesada, para escolher os pesos.
- `ajustar`: em OOF, escolhe os pesos da média pesada, treina o stacking e escolhe os limiares de todos.
- `votar`: cada modelo decide e ganha a maioria. Se os três discordarem, decide a média.
- `diversidade`: quanto erram e discordam os modelos na zona do coração.
- `testar_paciente`: mede tudo no teste.
- `curvas_roc`: curvas ROC com 5% dos píxeis de teste de cada volume.

*Resultado:* individuais 74,2 a 74,5 (sem diferença entre eles); média 75,5; **stacking 76,1**.

*Porque os limiares do stacking são acima de 1 (cerca de 1,9; 1,5; 1,2):* o stacking é treinado com píxeis ao acaso, ou seja, com 96% de fundo. Ao contrário dos outros, é cauteloso, e o limiar tem de o puxar para o coração.

### `curvas_roc.py`
Desenha a figura ROC a partir dos CSV. Não tem funções nem treina nada.

### `hierarquico_rv_cv.py`
A experiência da secção 4.4. Tem a sua própria `descobrir_pacientes`, `_subamostrar_se_preciso` (limita o número de amostras) e `guardar_figura_comparacao`. **Atenção:** a tabela de limiares da histerese é medida no teste. Escolher limiares por ela seria fuga de dados.

---

## 9. Tarefa IV (`tarefa4/`)

### `mrf.py`: o modelo

```
E(x) = soma de D_p(classe do píxel)  +  λ × soma, em vizinhos, de w × V(classes)
       "ouve o classificador"            "vizinhos devem ser iguais"
```

- `termo_dados`: D = −log(probabilidade), já com o limiar. Probabilidade 0,9 custa 0,1; probabilidade 0,1 custa 2,3.
- `vizinhancas`: lista os pares de vizinhos (vizinhança-8) e o peso de cada um. Em Potts, 1 a dividir pela distância. Com contraste, multiplica por `exp(−ΔI²/2β)`: sobre um contorno, separar é barato.
- `energia`: calcula E(x).
- `_corte_minimo`: monta o grafo e faz o corte mínimo, com o PyMaxflow ou, se não existir, o SciPy.
- `expandir`: um passo do alpha-expansion. Cada píxel escolhe entre ficar como está ou mudar para a classe α, e o corte decide todos ao mesmo tempo.
- `alpha_expansion`: repete para as 4 classes até a energia deixar de descer.

*Porque −log:* minimizar a soma dos −log é o mesmo que maximizar o produto das probabilidades.

*Porque alpha-expansion:* um corte só separa dois lados e temos 4 classes. Fazem-se vários cortes de duas opções.

### `testar_mrf.py`
- `testar`: em 60 grelhas de 2×4 píxeis, experimenta **todas** as soluções e confirma que cada corte é o melhor possível.

### `graph_cuts_cv.py`: a experiência
- `caixa`: retângulo à volta do coração previsto. Fora dele é fundo, e o grafo fica muito menor.
- `prever_caixas`: probabilidades dos três modelos dentro da caixa.
- `segmentar`: corre as variantes de MRF em cada fatia.
- `dsc_lambdas`: DSC de cada λ (0,25 a 8) nas previsões OOF.
- `preparar_fold`: repete a tarefa III só com os pacientes de treino.
- `testar_paciente`: mede no teste com o λ escolhido.

No fim, confirma que **sem MRF** repete a tarefa III (diferença máxima 0,0005).

*Resultado:* stacking 76,1 → **77,4** com Potts (28 de 40 pacientes, p < 0,001). λ foi sempre 0,5 ou 1.

### Os restantes
- `guardar_segmentacoes.py` (`segmentar_paciente`): guarda as máscaras do melhor sistema e confirma que o DSC é o mesmo.
- `figuras_fatias.py` (`pintar`, `figura`): melhores e piores fatias, e DSC da base ao ápex.
- `analise_erros.py` (`distancia_fronteira`): corrige um tipo de erro de cada vez para ver quanto pesa. São limites teóricos, não resultados nossos.

### Fora das tarefas
- `relatorio/gerar_figuras.py`: figuras e tabelas do anexo. `pt` (vírgula decimal), `limpar` (estilo), `fig_sistema`, `fig_localizacao`, `fig_roc`, `fig_lambda`, `tabelas_volumes`.
- `estudo_teorico/limiarizacao_otsu.py`: até onde chega o Otsu no LV. `segmentar_lv` (o método), `avaliar` (mede), `figura`.
- `arquivo_exploracao/`: versões antigas. Não usar para resultados.

---

## 10. Perguntas prováveis

**Porque é que a posição não é batota? O docente disse para não usar (x, y).**
Não usamos a posição na imagem. Usamos a distância ao coração, que o programa encontra sozinho. Se o coração aparecer noutro canto, os valores são os mesmos. E medimos: com x, y absolutos o resultado é pior (57,4% contra 67,2%).

**E se a localização falhar?**
Tudo o resto falha, porque a distância é a característica mais importante. Nos 40 pacientes, o maior erro foi 13,8 mm, menos do que o raio mínimo de LV que procuramos (14 mm).

**Porque é que o coração é encontrado com as duas fases?**
Porque o movimento é a melhor pista. É também uma limitação: o sistema precisa das duas.

**Porque não usaram todos os píxeis no treino?**
São centenas de milhares por volume, quase todos fundo e muito parecidos. E 1000 píxeis aleatórios a mais por volume não mudaram nada.

**Porque é que mais erros pioraram?**
O facto medido é que 1000 pioram e 500 não. A explicação provável, que não testámos diretamente, é que muitos erros estão em zonas ambíguas e em excesso distorcem o que o modelo aprende.

**A melhoria da tarefa II é significativa?**
Pouco. p = 0,017, mas fizemos várias comparações e com correção não passava. Dizemos isso no relatório.

**Porque é que o stacking ganha à média?**
A média trata todos por igual. O stacking aprende em quem confiar para cada classe. A diferença é pequena (0,7 pontos) mas consistente (28 de 40 pacientes).

**Porque é que Potts, o mais simples, foi o melhor?**
No stacking, ganhou no teste e também nas previsões OOF dos 5 folds. Uma razão possível é o gradiente já estar nas características, e o contraste repetir informação.

**Qual é a diferença entre graph cuts e morfologia?**
A morfologia só vê a forma da máscara. O graph cut vê também as probabilidades: muda um píxel duvidoso, mas não um de que o classificador tem certeza.

**Porquê 2D e não 3D nos graph cuts?**
As fatias estão a 5 a 10 mm e os píxeis a cerca de 1,5 mm. Vizinhos entre fatias estão muito mais longe, e a ligação seria menos fiável.

**Porque é que o AUC é 99% e o DSC só 77%?**
O AUC conta o fundo fácil, que é quase tudo. O DSC só olha para a estrutura.

**Porque é que o RV é o pior?**
Tem parede fina, forma de meia-lua e muda muito entre fatias. No ápex quase desaparece. E em sístole prevemos RV em fatias da base onde já não existe (26% dos erros do RV nessa fase).

**O que é que ainda se podia ganhar?**
Os erros até 2 mm da fronteira valem até 12,7 pontos, o ápex só 2,0. O próximo passo seria juntar informação de forma ao graph cut.

**Os 77,4% são de confiança?**
Nenhum modelo treinou com o paciente em que foi testado, e os limiares e λ vieram só do treino. A ressalva é que escolhemos *entre variantes* a olhar para os mesmos 40 pacientes, por isso pode estar ligeiramente otimista.

**Como sabem que o graph cut está bem programado?**
Testámos 60 casos pequenos contra a solução por força bruta, e com λ = 0 repete a tarefa III.

**Um método simples não chegava?**
Medimos. Otsu à volta do centro dá 75,5% no LV, contra 84,2% do nosso sistema. Em diástole vai bem (85,5%), mas falha em 12 volumes de sístole. E o Otsu sozinho não separa o RV nem o miocárdio.

---

## 11. Treinar a defesa

Tenta explicar em voz alta, sem ler:
1. O caminho de um píxel, da imagem até à decisão final.
2. O que é OOF e porque é preciso.
3. Como se encontra o coração.
4. O que faz cada termo da energia, e o que acontece se λ for enorme (tudo fica fundo ou uma mancha só: em OOF, com λ = 8 o Potts desce para 49,9%).
5. Duas limitações do trabalho e como as resolverias.

Se correres um script, corre primeiro um rápido: `python tarefa4/testar_mrf.py` ou `python tarefa1/localizacao_coracao.py`. Os de validação cruzada demoram muito mais.
