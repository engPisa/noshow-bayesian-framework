# Predição de No-show com Redes Bayesianas — TCC

Framework de normalização e engenharia de dados para predição de *no-show* em sistemas de agendamento, com
Redes Bayesianas e delimitação de variáveis pelo Manto de Markov.

**Autores:** Cesar Augusto da Silva Pisa e Natan Felipe Kainak Arend · **Orientador:** Prof. Vinicius Tessele
· Engenharia de Software, Faculdade Donaduzzi (2026)

## Estrutura

```
data/raw/            base original (não versionada; ver Instalação)
data/external/       histórico meteorológico do Open-Meteo + validação (ver README próprio)
data/processed/      base de variáveis gerada pelo notebook 02 (não versionada)
src/noshow/          o framework
  data.py              carga e ID aproximado do paciente
  weather.py           correção e preenchimento do clima
  features.py          engenharia de variáveis e discretização
  bayes.py             estrutura, Manto de Markov, CPTs e inferência
  evaluation.py        validação cruzada agrupada por paciente e métricas
  pipeline.py          escalonamento + SMOTENC (com ausentes) e métricas por limiar
  experiments.py       configurações dos experimentos H1/H3
  benchmark.py         divisões 70/30, regressão logística, LightGBM (Optuna) e bootstrap por paciente
  registry.py          registro dos experimentos 70/30 (v1, v2, v3, ...) e geração das bases de modelagem
  operational.py       avaliação com várias origens no tempo, métrica de decisão e subgrupos
  linkage.py           ligação de pacientes pela agenda semanal (resultado negativo documentado)
notebooks/
  00_eda.ipynb                  análise exploratória (formato do desafio de EDA)
  01_diagnostico.ipynb          qualidade, vazamento e estrutura de validação
  02_engenharia_variaveis.ipynb variáveis candidatas → data/processed/features.parquet
  03_rede_bayesiana.ipynb       estrutura, Manto de Markov e H2
  04_experimentos.ipynb         dados brutos × framework (H1/H3), validação cruzada e temporal
  08_validacao_sensibilidade_e_base_externa.ipynb  subgrupos sem ID, validação externa (OpenML 43439) e teste de recuperação
  historico/                    tentativas exploratórias anteriores ao protocolo final; não sustentam os resultados do artigo
    05_experimento_vN.ipynb       um notebook por experimento 70/30 (agrupado e temporal)
    06_avaliacao_operacional.ipynb  7 origens no tempo, alertas, subgrupos, cenário com ID e retroalimentação
    07_ligacao_por_agenda.ipynb   tentativa de reconstruir o ID pela agenda: validação e decisão de não aplicar
scripts/run_h3.py    calcula os experimentos revisados do notebook 04, com validação interna
scripts/audit_article_splits.py  verifica sobreposição externa/interna de registros
scripts/compare_article.py  compara a versão anterior e a ajustada nos mesmos folds
scripts/novo_experimento.py  gera o notebook de um experimento registrado
scripts/rastreabilidade.py   valida requisitos.yml, gera REQUISITOS.md e sincroniza as issues
requisitos.yml       fonte única dos requisitos (RF/RNF/CA) com implementação, verificação e entrega
REQUISITOS.md        matriz de rastreabilidade gerada a partir de requisitos.yml
resultados/          métricas por fold dos experimentos
tests/               testes automatizados (pytest)
```

## Instalação

Requer [uv](https://docs.astral.sh/uv/) e Python 3.12.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python -m ipykernel install --user --name tcc-noshow --display-name "TCC no-show (.venv)" \
    --env PYTHONHASHSEED 0
.venv/bin/nbstripout --install --attributes .gitattributes   # limpa as saídas dos notebooks no commit
```

A base de dados **não é versionada**. Coloque o arquivo `medical-appointments-no-show-en.csv` em `data/raw/`
antes de executar os notebooks.

No VS Code/Jupyter, selecione o kernel **"TCC no-show (.venv)"**. Os notebooks devem ser executados em ordem
(00 → 04 e 08); o 02 gera a base usada pelo 03 e pelo 04. Os notebooks de `historico/` podem ser executados depois; as bases dos experimentos 05/06 são geradas automaticamente
na primeira execução (`noshow.registry.build_bases`). O notebook 04 carrega os resultados de
`resultados/artigo_sem_sobreposicao/completo/`; para recalculá-los: `PYTHONHASHSEED=0 .venv/bin/python scripts/run_h3.py`.
Os CSVs antigos da raiz de `resultados/` permanecem como histórico do protocolo anterior.

## Protocolo do artigo (notebooks 01–04)

O protocolo atual agrupa pacientes identificados e registros iguais pelos campos originais, incluindo
data/hora e excluindo `no_show` e `no_show_reason`. Os grupos são unidos de forma transitiva; nenhuma linha
é removida e o grupo não entra como preditor. A regra vale na divisão externa e no holdout interno.
A auditoria verificou zero sobreposição em 15 folds externos e 15 holdouts internos:

```bash
PYTHONHASHSEED=0 .venv/bin/python scripts/audit_article_splits.py
```

Arquivos em `resultados/artigo_sem_sobreposicao/auditoria_divisoes.csv` e `.json`.
O relatório da reavaliação fica em
[Resultados sem sobreposição](resultados/artigo_sem_sobreposicao/RELATORIO.md).
A rodada em `resultados/artigo_ajustado/` é histórica e contém sobreposição de registros;
suas métricas não devem substituir a reavaliação atual.

O fluxo revisado aprende o agrupamento de cidades e os domínios categóricos apenas no treino.
O notebook 03 mantém ESS=1 para isolar a comparação de H2. No 04, BIC é o critério principal
da CV, seguindo o PDF; AIC pode ser executado separadamente com `--criterio-cv aic`.
A validação temporal apresenta ambos como sensibilidade. A suavização BDeu
(ESS entre 1, 10 e 100) é escolhida por Average Precision em um holdout interno: agrupado por paciente e registros iguais na CV,
temporal na avaliação futura. No protocolo ajustado, a mesma seleção interna escolhe 3 ou 5 faixas de
discretização e, quando há SMOTENC, razão minoritária/majoritária de 0,25, 0,50 ou 1,00.
O teste externo não escolhe os parâmetros; k permanece em 5.
Os folds repetidos compartilham observações; os testes estatísticos correspondentes são exploratórios.

No SMOTENC, somente os sintéticos recebem correção das relações idade/faixa etária,
temperatura/intensidade e chuva/intensidade. A taxa de faltas anteriores deixa de entrar independentemente
na distância do SMOTENC e é recalculada das contagens sintéticas, preservando os registros originais.
As contagens interpoladas continuam contínuas. Isso não garante coerência de todas as relações entre atributos.
A correção das probabilidades pela proporção original das classes preserva o ranking;
seu benefício deve ser avaliado pelo Brier, sem pressupor melhora da PR-AUC.

```bash
# Piloto de integração: um fold, sem concluir as hipóteses
PYTHONHASHSEED=0 .venv/bin/python scripts/run_h3.py cv --max-folds 1

# Execução completa: 15 folds e a divisão temporal, nas sete configurações
PYTHONHASHSEED=0 .venv/bin/python scripts/run_h3.py

# Sensibilidade sem clima observado, em pasta separada
PYTHONHASHSEED=0 .venv/bin/python scripts/run_h3.py --sem-clima --saida resultados/artigo_sem_clima
```

O padrão é `--protocolo ajustado`. As grades podem ser definidas por `--n-bins-grid` e `--sampling-grid`.
`--protocolo anterior` mantém cinco faixas e balanceamento 1:1, ainda com seleção interna de ESS;
nesse perfil, `--n-bins` e `--sampling-strategy` definem valores fixos. Para ablações, há
`--sem-ajuste-ess`, `--sem-reparo-sinteticos` e `--sem-correcao-priori`; use uma `--saida` diferente.
O manifesto `protocolo.json` registra parâmetros, versões, hashes do código e dos dados e o estado de conclusão.
O notebook 04 rejeita resultados incompletos/pilotos; altere `SAIDA` para analisar uma pasta alternativa.

Para comparar as duas versões de forma pareada (15 folds, sete configurações e temporal BIC/AIC):

```bash
PYTHONHASHSEED=0 .venv/bin/python scripts/compare_article.py --prepare
PYTHONHASHSEED=0 .venv/bin/python scripts/compare_article.py
PYTHONHASHSEED=0 .venv/bin/python scripts/compare_article.py --collect
```

A comparação salva uma cópia do código, verifica os hashes antes de cada execução e permite retomada
por tarefa concluída. Para distribuir o cálculo, execute processos separados com `--jobs N --job-index I`,
com I de 0 a N−1. A consolidação exige as 17 tarefas completas (238 avaliações externas).
Resultados em `resultados/artigo_sem_sobreposicao/comparacao/`; o coletor também alimenta a pasta `completo/` do notebook 04.
Para repetir após mudar código/dados, use uma pasta `--saida` nova.

Além de Average Precision (chamada PR-AUC nas tabelas), ROC-AUC e Brier, compara-se recall com orçamento
igual a 10% dos agendamentos. Empates no corte usam acertos esperados sob seleção uniforme;
não se usa a ordem das linhas para privilegiar acertos. Isso é uma avaliação retrospectiva por lote.

**Instante da predição:** a avaliação temporal pressupõe consultas previstas sequencialmente,
com os desfechos de dias anteriores disponíveis antes de cada nova predição. Não é uma emissão única de todas
as previsões na data de corte. Clima observado do próprio dia não está necessariamente disponível antes da
consulta: a configuração sem clima é necessária para avaliar esse cenário de lembretes antecipados.
A janela temporal já foi explorada durante o desenvolvimento; não equivale a uma validação externa inédita.

## Registrar um novo experimento

Cada experimento 70/30 tem o próprio notebook, e todos usam as mesmas divisões, para que as comparações sejam
pareadas.

1. Acrescente uma entrada `"vN"` em `EXPERIMENTOS` (`src/noshow/registry.py`): título, o que muda, base e variáveis.
2. `.venv/bin/python scripts/novo_experimento.py vN` → cria `notebooks/historico/05_experimento_vN.ipynb`.
3. Execute o notebook: ele roda o experimento, salva em `resultados/experimentos/vN/` e compara com a versão
   anterior.
4. Escreva a análise em `resultados/experimentos/vN/registro.md`, rode o passo 2 de novo e reexecute o notebook.

| Versão | Experimento |
|---|---|
| v1 | Linha de base 70/30 (variáveis do notebook 02) |
| v2 | + histórico recente, por especialidade, feriados, ordem no dia |
| v3 | + ligação aproximada de pacientes |
| v4 | + recalibração trimestral na divisão temporal |
| v5 | recalibração com janela deslizante de 12 meses |
| v6 | ajuste do nível de risco (correção da priori), sobre a v4 |
| v7 | + histórico suavizado, recência e partida a frio |
| v8 | rótulo limpo (sem cancelamentos avisados no treino) |

## Contribuição

- Commits em [Conventional Commits](https://www.conventionalcommits.org/pt-br/), **somente o header** (sem body),
  por exemplo `feat(features): adiciona histórico recente`. O CI rejeita commits fora do padrão.
- Cada entrega vira uma issue (templates em `.github/ISSUE_TEMPLATE`) dentro da milestone da fase e um PR para a
  `main` seguindo `.github/PULL_REQUEST_TEMPLATE/default.md`, fechando a issue com `Closes #n`.
- **Requisitos com numeração global** (`RF-NNN`, `RNF-NNN`, `CA-NNN`), nunca reiniciada por issue. A fonte única é
  `requisitos.yml`: cada requisito aponta implementação, verificação e PR de entrega. Para incluir ou alterar um
  requisito, edite o YAML e rode `.venv/bin/python scripts/rastreabilidade.py --sincronizar`, que valida a fonte,
  regenera a matriz [`REQUISITOS.md`](REQUISITOS.md) e atualiza o corpo das issues (inclusive as fechadas).
- Os notebooks são versionados **sem saídas** (filtro `nbstripout`).
- A base de dados e as predições linha a linha não são versionadas.

## Testes

```bash
.venv/bin/python -m pytest tests
```

## Reprodutibilidade

- **`PYTHONHASHSEED=0`**: o Hill Climbing do pgmpy desempata pela ordem de iteração de conjuntos, que depende
  dessa semente. O comando de instalação acima já a fixa no kernel. Sem ela, arestas periféricas da rede podem
  variar entre execuções (o Manto de Markov não muda).
- Validação cruzada com sementes fixas (`seed=42` e seguintes) em `noshow.evaluation.repeated_group_folds`.
- O histórico do Open-Meteo pode ser baixado de novo com `noshow.weather.download_openmeteo()`.
