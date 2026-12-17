# Relatório de Alterações Pós-Banca e Padronização Modular SBC

Este documento registra todas as correções aplicadas a partir dos **dois exemplares impressos anotados pela banca em 01/12/2026** (`Foto.pdf`: **Fabi/Rô**, págs. 1–10; **Profa. Letícia**, págs. 11–19), além da **reorganização modular do projeto LaTeX segundo o padrão da Sociedade Brasileira de Computação (SBC)** e da inclusão da citação formal do repositório de software (`v1.0.0`).

---

## 1. Arquivos Gerados (Pasta `versao_final_corrigida/`)

- **PDF final compilado (12 páginas exatas, 0 `Overfull \hbox`, 0 avisos no BibTeX):** `artigo_final_corrigido.pdf`
- **Pacote ZIP pronto para importação direta no Overleaf:** `artigo_final_corrigido_overleaf.zip`
- **Código-fonte LaTeX modularizado (padrão SBC):** `latex_sbc/`
  - `main.tex` — preâmbulo SBC, metadados de título/autores (com ORCID `0009-0003-2336-1976`) e inclusão modular das seções;
  - `secoes/00_resumo.tex` — *Abstract* (14 linhas) e *Resumo* (14 linhas);
  - `secoes/01_introducao.tex` — Seção 1 (Introdução);
  - `secoes/02_fundamentacao.tex` — Seção 2 (Fundamentação Teórica);
  - `secoes/03_metodologia.tex` — Seção 3 (Metodologia);
  - `secoes/04_resultados.tex` — Seção 4 (Resultados e Discussão, em texto corrido);
  - `secoes/05_conclusao.tex` — Seção 5 (Considerações Finais);
  - `figuras/fig_fluxograma.tex` — Figura 1 (fluxograma TikZ das 6 etapas);
  - `tabelas/tab_h2.tex`, `tabelas/tab_resultados.tex` e `tabelas/tab_hipoteses.tex` — Tabelas 1, 2 e 3 isoladas;
  - `referencias.bib`, `sbc-template.sty`, `sbc.bst` e `caption2.sty`.

---

## 2. Atendimento às Correções do Exemplar 1 ("Fabi / Rô", Págs. 1–10)

| # | Pág. da foto | Solicitação manuscrita | Alteração realizada | Arquivo alterado |
|---|---|---|---|---|
| 1 | Pág. 1 | Verbos do Resumo no passado (*"avalia → avaliou"*, *"é → foi"*, *"Comparam-se → Comparou-se"*) | Passados os verbos do *Resumo* e do *Abstract* para o pretérito (*"Este estudo avaliou..."*, *"A métrica principal foi..."*, *"Compararam-se..."*). | `secoes/00_resumo.tex` |
| 2 | Pág. 2 | Contextualizar o país dos levantamentos na Introdução (`18,8%` → *"estudos nos EUA"*; `38,6%` → *"no Brasil"*) | Explicitado: *"taxas de ausência de 18,8% em estudos nos Estados Unidos [Kheirkhah et al. 2016] e de 38,6% em consultas especializadas no Brasil [Farias et al. 2019]"* (também reforçado na Seção 2.1). | `secoes/01_introducao.tex`, `secoes/02_fundamentacao.tex` |
| 3 | Pág. 3 | Equação (2): *"Não explicou como a equação (1)"* — definir $X_i$, $n$ e $\mathrm{Pais}(X_i)$ | Adicionada logo abaixo da Equação (2) a definição completa: $X_i$ (cada variável aleatória do modelo, $i = 1, \ldots, n$), $n$ (número total de variáveis) e $\mathrm{Pais}(X_i)$ (conjunto de variáveis que são pais diretos do nó $X_i$ no DAG, vazio quando não há pais). | `secoes/02_fundamentacao.tex` |
| 4 | Pág. 4 | *"Complementar a descrição da proposta: incluir a discretização e aprendizagem da estrutura da Rede Bayesiana conforme descritos na Etapa 3 e 4 (Figura 1)"* | Completado o parágrafo final da Seção 2.3 para encadear explicitamente escalonamento, balanceamento com SMOTENC sobre atributos mistos, **discretização por quantis**, **aprendizado da estrutura do DAG da Rede Bayesiana** e seleção pelo Manto de Markov. | `secoes/02_fundamentacao.tex` |
| 5 | Págs. 5, 9, 10 | Circularam `pipeline` → *"itálico"* | Aplicado `\textit{pipeline}` em todas as ocorrências do texto em português. | Todas as seções |
| 6 | Pág. 5 | Figura 1: *"inserir texto depois figura"* (apresentar parágrafo introdutório antes da figura) | Incluído parágrafo introdutório abrindo a Seção 3.3 e referenciando a Figura 1 **antes** de `\input{figuras/fig_fluxograma}`, seguido do detalhamento das etapas abaixo da figura. | `secoes/03_metodologia.tex` |
| 7 | Pág. 5 | *"Melhorar essa frase. Você explica as etapas. 'Sempre ajustadas só no treino': adiciona na etapa a qual descreve"* | Retirada a cláusula genérica da frase inicial e explicitado dentro de cada etapa que estima parâmetros (Etapas 2, 3, 4 e 5) que o ajuste ocorreu exclusivamente no conjunto de treino. | `secoes/03_metodologia.tex` |
| 8 | Pág. 6 | Seção 3.5 (Aspectos éticos): *"SÃO DADOS PÚBLICOS. Somente apresentar a fonte. Pedi alteração nos relatórios e correções anteriores"* | Removida a subseção 3.5 separada (e as citações jurídicas de LGPD/CNS) e integrada na Seção 3.1 a apresentação objetiva da fonte pública sob licença CC BY 4.0, sem identificadores civis diretos nem coleta primária, com resultados apenas agregados. | `secoes/03_metodologia.tex`, `referencias.bib` |
| 9 | Pág. 6 | Seção 4: *"Retirar subtópicos e deixar texto corrido"* | Removidas todas as subdivisões `\subsection` (`4.1` a `4.5`) da Seção 4, mantendo o texto corrido com transições coesas entre os parágrafos. | `secoes/04_resultados.tex` |
| 10 | Págs. 7 e 8 | *"retirar negrito"* nos vereditos `(H2 confirmada)`, `H3 foi sustentada...` e `H1 foi parcialmente sustentada` | Removida a formatação `\textbf{...}` dos três vereditos no corpo da Seção 4. | `secoes/04_resultados.tex` |
| 11 | Pág. 7 | Abaixo da Tabela 1: *"Fonte: ..."* | Incluído `Fonte: Os autores (2026).` no rodapé das Tabelas 1, 2 e 3. | `tabelas/tab_h2.tex`, `tabelas/tab_resultados.tex`, `tabelas/tab_hipoteses.tex` |

---

## 3. Atendimento às Correções do Exemplar 2 ("Profa. Letícia", Págs. 11–19)

| # | Pág. da foto | Solicitação manuscrita | Alteração realizada | Arquivo alterado |
|---|---|---|---|---|
| 12 | Págs. 11–19 | Grifos em laranja (`🟧 - colocar em itálico`): `No-show` e `Framework` no título, `pipeline` e `Recall` em todo o texto | Padronizados `\textit{No-show}` e `\textit{Framework}` no título e `\textit{pipeline}` e `\textit{Recall}` em 100% do texto em português (conferido por script automatizado: 0 ocorrências sem itálico). | `main.tex`, `secoes/*.tex` |
| 13 | Pág. 11 | `SUS` no Resumo: *"Apresentar nome por extenso na 1ª ocorrência da sigla"* | Expandido para *Sistema Único de Saúde (SUS)* na primeira menção do Resumo. | `secoes/00_resumo.tex` |
| 14 | Pág. 11 | *"O SMOTENC elevou a AP..."* → *"SMOTENC e RobustScaler. Acho que não é SMOTENC isolado, né?"* | Corrigido no *Resumo*, no *Abstract* e nas *Considerações Finais* para *"A combinação de RobustScaler e SMOTENC nos atributos originais"*. | `secoes/00_resumo.tex`, `secoes/05_conclusao.tex` |
| 15 | Pág. 11 | Rodapé do Resumo: *"Talvez indicar que a avaliação foi exploratória e que o teste já havia sido observado"* | Explicitado logo na abertura do *Resumo* e do *Abstract*: *"avaliou retrospectivamente, em caráter exploratório e com período de teste previamente observado"*. | `secoes/00_resumo.tex` |
| 16 | Pág. 12 | Introdução (Engenharia de Software): *"Explicitar, em uma frase, o que torna o artefato reutilizável e seu diferencial"* | Acrescentada frase objetiva detalhando o desacoplamento em etapas parametrizáveis por partição, reparo determinístico pós-reamostragem e registro automatizado de sementes, versões e *hashes*, citando o artefato `pisa2026noshowsoftware`. | `secoes/01_introducao.tex` |
| 17 | Pág. 12 | Hipótese H1 (`R@10%`): *"justificar escolha de 10%"* | Justificado como *"faixa adotada para simular capacidade operacional restrita de contato ativo"*. | `secoes/01_introducao.tex` |
| 18 | Pág. 13 | *Naive Bayes*: *"independência condicional entre os atributos, dada a classe"* | Acrescentado *", dada a classe"* à premissa do *Naive Bayes* na Seção 2.2. | `secoes/02_fundamentacao.tex` |
| 19 | Pág. 14 | SMOTE: *"trocar por: (SMOTE) busca mitigar os efeitos do desbalanceamento"*, *"informar k efetivamente usado"* e *"referenciar a implementação SMOTENC utilizada"* | Substituída a redação conforme sugerido, informado $k=5$ vizinhos e adicionada a referência formal da biblioteca `imbalanced-learn` (`Lemaître et al. 2017`). | `secoes/02_fundamentacao.tex`, `referencias.bib` |
| 20 | Pág. 14 | `ROC-AUC`: *"expandir sigla na 1ª ocorrência"* | Expandida na 1ª ocorrência da Seção 2.3 (*Area Under the Receiver Operating Characteristic Curve*, ROC-AUC). | `secoes/02_fundamentacao.tex` |
| 21 | Pág. 14 | Seção 3.1: *"26 atributos — lista?"*, *"definir CID"* e *"explicar tratamento dos registros sem chave e como lidaram com possíveis colisões"* | Detalhados os grupos dos 26 atributos originais (remetendo a lista completa ao repositório citado), expandido *Classificação Internacional de Doenças -- CID* e explicado o estado `ausente`, o agrupamento por assinatura idêntica e a possibilidade de colisões/fragmentação na chave demográfica aproximada. | `secoes/03_metodologia.tex` |
| 22 | Pág. 15 | Teste sintético: *"indicar a equação ou arquivo do gerador sintético"* | Informada a formulação logística direta $p_{\text{true},i} = [1 + \exp(-\eta_i)]^{-1}$ ($X \to Y_{\text{sim}}$) e a função `build_semisynthetic_1b_forward` em `notebooks/08_validacao_sensibilidade_e_base_externa.ipynb`. | `secoes/03_metodologia.tex` |
| 23 | Pág. 15 | Seção 3.2 (`Python 3.11`): *"README do repo diz 3.12"* | Uniformizado para `Python 3.12 (compatível com Python 3.11+)`, alinhado ao `README.md` e ao `pyproject.toml` da versão `1.0.0`. | `secoes/03_metodologia.tex` |
| 24 | Pág. 15 | Seção 3.3: Etapa 3 (*"indicar regras de reparo e onde estão implementadas"*), Etapa 5 (*"CPTs com distribuição a priori BDeu"*) e Etapa 6 (*"indicar fórmula da correção de prevalência"*) | Descritas as regras determinísticas de reparo com caminho `src/noshow/pipeline.py`, adotado *"distribuição a priori BDeu"* e incluída a fórmula exata $\tilde{p} = \frac{p(\pi/\pi_s)}{p(\pi/\pi_s) + (1-p)[(1-\pi)/(1-\pi_s)]}$. | `secoes/03_metodologia.tex` |
| 25 | Pág. 16 | Seção 3.4 (`razão entre classes`): *"explicitar que razão é essa e onde que é aplicada"* | Explicitado que se trata da proporção alvo $N_{\text{min}}/N_{\text{maj}}$ entre exemplos da classe minoritária e da majoritária após a geração sintética aplicada exclusivamente ao conjunto de treino. | `secoes/03_metodologia.tex` |
| 26 | Pág. 17 | Tabela 2: *"definir CV"* e *"definir Temp."* | Incluídas as definições `CV, validação cruzada agrupada; Temp., corte temporal` no início da legenda da Tabela 2. | `tabelas/tab_resultados.tex` |
| 27 | Pág. 17 | Subgrupos: *"preferir: o modelo apresentou discriminação nos registros com chave disponível"* | Substituída a frase final do parágrafo de subgrupos por *"Nesse modelo, portanto, apresentou-se discriminação acima do acaso apenas nos registros com chave disponível."* | `secoes/04_resultados.tex` |
| 28 | Pág. 18 | Validação externa (`0,6982`): *"repetição na frase seguinte"* | Removida a menção duplicada ao `0,6982` da antecedência isolada, mantendo uma única frase clara. | `secoes/04_resultados.tex` |
| 29 | Pág. 18 | Limitações: *"mudar: não produziram melhora substancial no protocolo avaliado"* | Substituído *"não alteraram o teto de desempenho"* exatamente por *"não produziram melhora substancial no protocolo avaliado"*. | `secoes/04_resultados.tex` |
| 30 | Pág. 19 + Cesar | Rastreabilidade do artefato e citação formal do repositório GitHub | Adicionada e citada a entrada `pisa2026noshowsoftware` (`v1.0.0`, licença MIT, URL do repositório e commit `90f21b5afb461c8d0040533bc27696413d254632`). | `referencias.bib`, `secoes/01_introducao.tex`, `secoes/03_metodologia.tex`, `secoes/04_resultados.tex`, `secoes/05_conclusao.tex` |
