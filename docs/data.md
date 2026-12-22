# Data

## How to get it

Six files `RAIS_VINC_PUB_*.7z` in `ftp://ftp.mtps.gov.br/pdet/microdados/RAIS/2025/`, saved as `rais_2025_<region>.7z`. [`tech-jobs-brazil`](https://github.com/amaral-code/tech-jobs-brazil) has a script that downloads them (`python -m extract.download`).

`extract.rais` keeps the rows of 29 technology occupations. `extract.prepare` keeps contracts under the labour law that started before 2025, were paid in January and were still active on 31 January. It then divides people at random: 70% to train and 30% to test.

## Columns

| Column | Meaning |
|---|---|
| `resigned` | Target. 1 = asked to leave from February to December 2025 (reason 21). Dismissals count as 0 |
| `pay` | Pay of January, R$ |
| `tenure` | Months in the job on 1 January, lower limit of the band |
| `age`, `schooling`, `hours` | Age, schooling (1 to 11), hours a week in the contract |
| `sex`, `race`, `disability`, `nationality` | Official codes |
| `occupation`, `industry`, `legal_nature`, `contract` | CBO, CNAE 2.0, type of company, type of contract |
| `city`, `state` | IBGE codes |
| `small_company_tax` | 1 = company in the simplified tax system |

## Files in `results/`

`numbers.json` (every number of the README), `experiments_rais.csv`, `calibration.csv`, `influence.csv`, `rates.csv`, `new_employers_rais.json`, `personal_rais.json`.
