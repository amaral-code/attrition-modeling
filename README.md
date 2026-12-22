# Who will resign this year? A clean modelling pipeline, tested on real data

**On 31 January, which employees should a head of people talk to first?** The metric that moves is the share of the year's resignations that are in the list.

[**Open the dashboard**](https://amaral-code.github.io/attrition-modeling/) · [Diary of experiments](docs/diary.md) · [Notebook on Kaggle](https://www.kaggle.com/code/alphacreditengine/employee-attrition-a-small-honest-pipeline) · [Resumo em português](#resumo-em-português)

[![CI](https://github.com/amaral-code/attrition-modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/amaral-code/attrition-modeling/actions/workflows/ci.yml)

![Dashboard: resignations by tenure and pay, and forecast against what happened](docs/images/dashboard.png)

## Executive summary

772 thousand technology workers of Brazil, employed on 31 January 2025 (official RAIS records). 9.6% of them resigned by December.

1. **A list of the 10% with the highest risk has 23% of all resignations.** In that list 22% resign, 2.3 times the average. The model reaches an AUC of 0.705 on 231 thousand people it had never seen (95% interval: 0.701 to 0.708). In employers it has never seen, expect 0.682.
2. **Tenure and age say most of it.** 15.0% of people with less than three months of tenure resign, against 1.1% after 15 to 20 years. Pay counts too: 12.3% resign when they earn under 60% of the median of the same job and state, 6.3% when they earn over 160%.
3. **The model does not need sex, race, disability or nationality.** Without them the AUC goes from 0.704 to 0.703.

**Recommendation:** rank people with the model without those four columns, and start with the first 10%. If replacing someone costs three months of pay, and one talk in ten avoids a resignation, it is worth spending up to R$ 450 on each person in the list. With a random list the limit is R$ 197. Those two assumptions are mine; use your own numbers.

## Same pipeline, any competition

The code reads any folder in the format of a Kaggle competition (`train.csv`, `test.csv`, `sample_submission.csv`) with a yes-or-no target, and finds the columns by itself. It was made for [Playground Series S6E12, Predicting Employee Attrition](https://www.kaggle.com/competitions/playground-series-s6e12), open until 31 December 2026.

**One submission, on 22 December 2026.** The [public notebook](https://www.kaggle.com/code/alphacreditengine/employee-attrition-a-small-honest-pipeline) learned from 699,689 rows in 10 minutes:

| Model | AUC in five folds |
| --- | --- |
| Logistic regression | 0.83105 |
| LightGBM | 0.83560 |
| XGBoost | 0.83565 |
| Average of the two | 0.83586 |

The public score is **0.8372**, close to what the folds said. It is place 1,712 of 2,554 teams that day, below the middle; the first place had 0.8451. The pipeline went in as it was, with no idea made for this data. The average won in all five folds here too, by less than on the real data. These numbers are from the competition; the ones at the top of this page are from the real records.

To run it with your own account, accept the rules and:

```
python -m extract.kaggle playground-series-s6e12
python run.py data/playground-series-s6e12        # writes submission.csv
```

## How I decide what stays

Nine experiments, always in the same five folds. An idea stays only if it wins in **every** fold and by more than twice the error of the difference.

| Experiment | AUC | Decision |
|---|---|---|
| Logistic regression | 0.6877 | keep |
| LightGBM | 0.7042 | keep |
| + pay against the same job nearby | 0.7041 | drop |
| + rates by category | 0.7047 | drop: not in every fold |
| Bigger trees | 0.7043 | drop |
| Slower, smaller trees | 0.7031 | drop |
| XGBoost | 0.7030 | drop alone |
| **Average of LightGBM and XGBoost** | **0.7058** | **keep** |

The test set was opened once, at the end: 0.7046, close to the 0.7058 of the folds.

## Run it

Python 3.13. The real data needs about 3 GB of official files (see [data](docs/data.md)); training takes about half an hour.

```
pip install -r requirements.txt
python -m extract.rais <folder with the RAIS 2025 files>
python -m extract.prepare
python run.py data/rais
pytest                      # small tables with known answers, no download
```

## Limits

- **One year.** The model was tested on other people of 2025, not on another year. Resignations change with the economy.
- **People of the same company are alike**, and the file does not name the company. This is why the result for new employers is lower.
- A high risk is not a cause. Raising the pay of someone in the list may not make them stay.
- Company size is out on purpose: the file has the size on 31 December, after people left.
- A list like this affects people. It should open a conversation, never justify a dismissal.

## Data

[RAIS 2025 microdata](https://www.gov.br/trabalho-e-emprego/pt-br/assuntos/estatisticas-trabalho/microdados-rais-e-caged), Ministry of Labour. Extracted on 2026-12-22. The records have no names or documents, and this repository has only totals. Columns and what was left out: [data](docs/data.md).

## Resumo em português

**Pergunta:** em 31 de janeiro, com quais pessoas o RH deve conversar primeiro para evitar pedidos de demissão?

- São 772 mil profissionais de tecnologia da RAIS 2025; 9,6% pediram demissão até dezembro.
- Os 10% com maior risco concentram 23% dos pedidos. Nessa lista, 22% saem, 2,3 vezes a média. A AUC é 0,705 em pessoas que o modelo nunca viu.
- Tempo de casa e idade explicam a maior parte. Sexo, raça, deficiência e nacionalidade quase não ajudam e podem ficar de fora.

**Recomendação:** começar pelos 10% com maior risco, com o modelo sem esses quatro dados. Se repor alguém custa três salários e uma conversa em dez funciona, vale gastar até R$ 450 por pessoa da lista.

O mesmo código rodou na competição do Kaggle de dezembro, em um [notebook público](https://www.kaggle.com/code/alphacreditengine/employee-attrition-a-small-honest-pipeline). Um envio, em 22/12/2026: nota pública 0,8372, posição 1.712 de 2.554 equipes, abaixo do meio da tabela. O código entrou como estava, sem nada feito só para aqueles dados.
