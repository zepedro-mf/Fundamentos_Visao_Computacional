---
name: relatorio
description: Escrever ou rever secções do relatório académico do projeto, em português de Portugal.
---
- Português de Portugal, conciso, focado em análise, implementação e avaliação
- Estrutura por tarefa: método, teste, resultados, discussão
- Cada conclusão apoiada num teste quantificado; relacionar com o estado da arte
- Máx. 12 páginas, sem índice; anexo e referências à parte
- Não inventar resultados nem referências; marcar com [FALTA] o que não houver

## Formato: LaTeX
- Escrever o relatório em `relatorio/main.tex`, com as referências em `relatorio/referencias.bib`
- Partir do template `relatorio/main.tex` (12pt, margens e capa do aluno): preencher as secções sem mudar o preâmbulo
- Sem `\tableofcontents`; referências e anexo (`\appendix`) no fim
- Tabelas com `booktabs`, geradas a partir dos ficheiros de resultados
- Figuras em `relatorio/figuras/`, com legenda e referidas no texto
- Citar com `\cite`; nunca criar entradas bib de fontes não verificadas
- Logótipos em `relatorio/Fotos template/`
- Se houver LaTeX instalado, compilar, corrigir erros e confirmar as 12 páginas; se não, avisar que não foi compilado
