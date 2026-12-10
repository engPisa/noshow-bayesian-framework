# Predição de *No-show* em Sistemas de Agendamento: um *Framework* Probabilístico com Normalização de Dados Heterogêneos

Repositório do artefato de software desenvolvido no Trabalho de Conclusão de Curso (TCC) de Bacharelado em
Engenharia de Software da Faculdade Donaduzzi (Toledo, PR, 2026).

- **Autores:** Cesar Augusto da Silva Pisa e Natan Felipe Kainak Arend
- **Orientador:** Prof. Vinicius Tessele

## Apresentação

O não comparecimento a atendimentos agendados (*no-show*) provoca ociosidade de recursos e dificulta a realocação
de vagas. Este repositório reúne o *pipeline* modular de pré-processamento desenvolvido para alimentar Redes
Bayesianas discretas na predição de *no-show*, bem como os notebooks, scripts, testes e resultados que sustentam a
avaliação apresentada no artigo.

O *pipeline* encadeia engenharia de atributos, escalonamento, balanceamento de classes com SMOTENC sobre atributos
mistos, discretização por quantis, aprendizado da estrutura da rede e seleção de variáveis pelo Manto de Markov.
Cada etapa constitui um módulo independente, o que permite comparar tratamentos dos dados mantendo o mesmo
classificador e registrar cada execução de forma reprodutível.

## Problema, objetivo e hipóteses

O problema de pesquisa consiste em verificar como o tratamento estruturado de dados heterogêneos de agendamento
afeta o desempenho preditivo e a parcimônia de Redes Bayesianas discretas. O objetivo é desenvolver e avaliar
retrospectivamente um *pipeline* modular, sem reivindicar interpretabilidade percebida por usuários ou eficácia de
intervenções. As hipóteses avaliadas são:

- **H1:** o pré-processamento aumenta a Precisão Média (AP, *Average Precision*) e o *Recall* nos 10% de
  agendamentos de maior risco (R@10%) no corte temporal;
- **H2:** o Manto de Markov reduz os parâmetros das Tabelas de Probabilidade Condicional (CPTs) sem alterar as
  métricas avaliadas;
- **H3:** o *pipeline* melhora a AP e a área sob a curva ROC (ROC-AUC) na validação cruzada em relação às
  variáveis originais.

## Fontes de dados

| Fonte | Descrição | Uso no trabalho |
|---|---|---|
| *Medical Appointments No-Show*, versão 1 (Salazar, 2023), licença CC BY 4.0 | 49.593 agendamentos de um serviço ambulatorial de reabilitação do Sistema Único de Saúde (SUS) no sul do Brasil, de 2016 a 2022 | Base principal (validação cruzada e corte temporal) |
| Open-Meteo, API histórica (reanálise ERA5), licença CC BY 4.0 | Série meteorológica diária de Itajaí/SC | Preenchimento de temperaturas ausentes; a chuva não é imputada (ver `data/external/README.md`) |
| OpenML `id=43439` (Hoppen, 2016) | 110.526 agendamentos com data de marcação | Validação em base independente |

A base principal **não é versionada** neste repositório. Para reproduzir os experimentos, o arquivo
`medical-appointments-no-show-en.csv` deve ser obtido na fonte original e colocado em `data/raw/`.

## Organização do repositório

```
data/raw/            base original (não versionada)
data/external/       histórico meteorológico do Open-Meteo e sua validação (ver README próprio)
data/processed/      base de variáveis gerada pelo notebook 02 (não versionada)
src/noshow/          implementação do framework
  data.py              carga da base e identificação aproximada do paciente
  weather.py           correção e preenchimento das variáveis climáticas
  features.py          engenharia de atributos e discretização
  bayes.py             estrutura da rede, Manto de Markov, CPTs e inferência
  evaluation.py        validação cruzada agrupada por paciente e métricas
  pipeline.py          escalonamento, SMOTENC com valores ausentes e métricas por limiar
  experiments.py       configurações dos experimentos de H1 e H3
  benchmark.py         divisões 70/30, regressão logística, LightGBM (Optuna) e bootstrap por paciente
  registry.py          registro dos experimentos 70/30 e geração das bases de modelagem
  operational.py       avaliação com várias origens no tempo, métrica de decisão e subgrupos
  linkage.py           ligação de pacientes pela agenda semanal (resultado negativo documentado)
notebooks/
  00_eda.ipynb                  análise exploratória
  01_diagnostico.ipynb          qualidade dos dados, vazamento e estrutura de validação
  02_engenharia_variaveis.ipynb geração das variáveis candidatas em data/processed/features.parquet
  03_rede_bayesiana.ipynb       estrutura, Manto de Markov e H2
  04_experimentos.ipynb         dados originais e tratados (H1 e H3) na validação cruzada e no corte temporal
  08_validacao_sensibilidade_e_base_externa.ipynb  subgrupos sem identificador, base externa e teste sintético
  historico/                    tentativas exploratórias anteriores ao protocolo final
    05_experimento_vN.ipynb       experimentos 70/30 versionados (v1 a v8)
    06_avaliacao_operacional.ipynb  avaliação com sete origens no tempo, alertas e subgrupos
    07_ligacao_por_agenda.ipynb   tentativa de reconstrução do identificador pela agenda
scripts/
  run_h3.py                    executa os experimentos do notebook 04 com seleção interna de hiperparâmetros
  audit_article_splits.py      audita a sobreposição de registros entre partições externas e internas
  compare_article.py           compara o protocolo anterior e o ajustado nas mesmas dobras
  novo_experimento.py          gera o notebook de um experimento registrado
  rastreabilidade.py           valida requisitos.yml, gera REQUISITOS.md e sincroniza as issues
requisitos.yml       fonte única dos requisitos funcionais, não funcionais e critérios de aceitação
REQUISITOS.md        matriz de rastreabilidade gerada a partir de requisitos.yml
resultados/          métricas por dobra e registros dos experimentos
tests/               testes automatizados (pytest)
```

Os notebooks em `notebooks/historico/` documentam tentativas exploratórias anteriores ao protocolo final. Eles são
mantidos por transparência, mas não sustentam os resultados apresentados no artigo.

## Ambiente e instalação

O ambiente requer Python 3.12 e o gerenciador [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python -m ipykernel install --user --name tcc-noshow --display-name "TCC no-show (.venv)" \
    --env PYTHONHASHSEED 0
.venv/bin/nbstripout --install --attributes .gitattributes
```

O último comando instala o filtro que remove as saídas dos notebooks no momento do *commit*.

## Execução dos experimentos

1. Coloque a base original em `data/raw/` e selecione o *kernel* "TCC no-show (.venv)".
2. Execute os notebooks na ordem 00, 01, 02, 03, 04 e 08. O notebook 02 gera a base de variáveis utilizada
   pelos notebooks 03 e 04.
3. O notebook 04 carrega os resultados de `resultados/artigo_sem_sobreposicao/completo/`. Para recalculá-los,
   execute:

   ```bash
   PYTHONHASHSEED=0 .venv/bin/python scripts/run_h3.py
   ```

4. Os notebooks de `notebooks/historico/` podem ser executados posteriormente. As bases dos experimentos 05 e 06
   são geradas automaticamente na primeira execução, por meio de `noshow.registry.build_bases`.

Os arquivos CSV localizados na raiz de `resultados/` correspondem ao protocolo anterior e são mantidos como
registro histórico.

## Protocolo de avaliação

- **Validação cruzada:** cinco dobras e três repetições (15 avaliações) com `StratifiedGroupKFold`, mantendo os
  registros de cada paciente reconstruído em uma única partição. A auditoria em
  `resultados/artigo_sem_sobreposicao/auditoria_divisoes.json` registra sobreposição nula entre partições.
- **Corte temporal:** treino até 2020 e teste em 2021 e 2022, sem ano e período entre os preditores.
- **Ajuste restrito ao treino:** categorias, escalonadores, SMOTENC, cortes de discretização, estrutura do grafo e
  CPTs são ajustados apenas no conjunto de treino. O conjunto de teste nunca recebe registros sintéticos.
- **Métricas:** AP como métrica principal; ROC-AUC, *lift*, Brier, P@10% e R@10% como métricas complementares.
  As comparações por dobra utilizam o teste de Wilcoxon pareado com correção de Holm, em caráter exploratório.

## Reprodutibilidade

- **Semente de *hash*:** o *Hill-Climb Search* do pgmpy desempata pela ordem de iteração de conjuntos, que depende
  de `PYTHONHASHSEED`. Por isso, a variável é fixada em `0` no *kernel* e nos scripts. Sem essa fixação, arestas
  periféricas da rede podem variar entre execuções, embora o Manto de Markov permaneça o mesmo.
- **Sementes das partições:** a validação cruzada utiliza sementes fixas (`seed=42` e subsequentes) em
  `noshow.evaluation.repeated_group_folds`.
- **Dados climáticos:** o histórico do Open-Meteo pode ser obtido novamente com
  `noshow.weather.download_openmeteo()`.

## Testes

```bash
.venv/bin/python -m pytest tests
```

## Registro de experimentos exploratórios

Os experimentos com divisão 70/30 possuem um notebook por versão e compartilham as mesmas divisões, o que permite
comparações pareadas. Para registrar uma nova versão:

1. Acrescente a entrada `"vN"` em `EXPERIMENTOS` (`src/noshow/registry.py`), com título, alteração realizada,
   base e variáveis.
2. Execute `.venv/bin/python scripts/novo_experimento.py vN` para criar
   `notebooks/historico/05_experimento_vN.ipynb`.
3. Execute o notebook, que salva os resultados em `resultados/experimentos/vN/` e os compara com a versão anterior.
4. Registre a análise em `resultados/experimentos/vN/registro.md`, repita o passo 2 e reexecute o notebook.

| Versão | Alteração avaliada |
|---|---|
| v1 | Linha de base 70/30 com as variáveis do notebook 02 |
| v2 | Inclusão de histórico recente, histórico por especialidade, feriados e ordem do atendimento no dia |
| v3 | Inclusão da ligação aproximada de pacientes |
| v4 | Recalibração trimestral na divisão temporal |
| v5 | Recalibração com janela deslizante de 12 meses |
| v6 | Ajuste do nível de risco por correção da priori, a partir da v4 |
| v7 | Inclusão de histórico suavizado, recência e tratamento de partida a frio |
| v8 | Rótulo sem cancelamentos avisados no treino |

## Rastreabilidade e convenções de desenvolvimento

- **Commits:** seguem o padrão [Conventional Commits](https://www.conventionalcommits.org/pt-br/), apenas com o
  cabeçalho, por exemplo `feat(features): adiciona histórico recente`. A integração contínua rejeita commits fora
  desse padrão.
- **Issues e pull requests:** cada entrega corresponde a uma issue, criada a partir dos modelos em
  `.github/ISSUE_TEMPLATE` e associada à milestone da fase, e a um pull request para a branch `main`, conforme
  `.github/PULL_REQUEST_TEMPLATE/default.md`, que encerra a issue com `Closes #n`.
- **Requisitos:** possuem numeração global (`RF-NNN`, `RNF-NNN` e `CA-NNN`). O arquivo `requisitos.yml` é a fonte
  única e associa cada requisito à implementação, à verificação e ao pull request de entrega. Após alterá-lo,
  execute `.venv/bin/python scripts/rastreabilidade.py --sincronizar`, que valida a fonte, regenera
  [`REQUISITOS.md`](REQUISITOS.md) e atualiza o corpo das issues.
- **Versionamento:** os notebooks são versionados sem saídas, e a base de dados e as predições por registro não
  são versionadas.

## Como citar

PISA, Cesar Augusto da Silva; AREND, Natan Felipe Kainak. **Predição de *no-show* em sistemas de agendamento:**
um *framework* probabilístico com normalização de dados heterogêneos. 2026. Trabalho de Conclusão de Curso
· Bacharelado em Engenharia de Software · Faculdade Donaduzzi, Toledo, 2026.
