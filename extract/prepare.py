"""Writes train.csv, test.csv, sample_submission.csv and solution.csv, in the format of a competition.

Question of each row: this person was employed on 31 January 2025. Will they resign by 31 December?

Only what is known on 31 January goes in. The file of the year has columns that tell the answer, and they stay out:
December pay, months worked, reason and month of leaving, days of sick leave, and size of the company on 31 December.
"""

import json

import duckdb
import numpy as np
import pandas as pd

from extract.rais import DATA, ROOT

SEED, TEST = 2025, 0.3
BANDS = [0, 3, 6, 12, 18, 24, 36, 48, 60, 84, 120, 180, 240]  # months; wide on purpose, see tenure()
RESIGNED = "21"
QUERY = """
select try_cast(replace("Vl Rem Janeiro SC", ',', '.') as double) as pay, trim("Mês Desligamento - Código")::int as left_month, trim("Motivo Desligamento - Código") as reason,
    try_cast(replace("Tempo Emprego", ',', '.') as double) as months, trim("Idade")::int as age, trim("Escolaridade Após 2005 - Código")::int as schooling,
    trim("Qtd Hora Contr")::int as hours, trim("Sexo - Código") as sex, trim("Raça Cor - Código") as race, trim("CBO 2002 Ocupação - Código") as occupation,
    trim("Município - Código") as city, trim("CNAE 2.0 Subclasse - Codigo") as industry, trim("Natureza Jurídica - Código") as legal_nature,
    trim("Ind Estabelecimento Participante SIMPLES - Código") as small_company_tax, trim("Ind Portador Defic - Código") as disability, trim("Nacionalidade - Código") as nationality,
    trim("Tipo Vínculo - Código") as contract
from read_parquet('{files}', union_by_name = true)
where trim("Mês Admissão - Código") = '0' and trim("Tipo Vínculo - Código") in ('10', '15', '20', '25', '60', '65', '70', '75')
"""


def tenure(months: pd.Series, left_month: pd.Series) -> pd.Series:
    """Tenure on 1 January, in bands. The file has the tenure on the last day of work, so the months of 2025 are taken off.

    The day of leaving is unknown: an exact number would differ a little between who stayed and who left, and give the answer away.
    """
    january = months - np.where(left_month == 0, 12, left_month - 0.5)
    return pd.cut(january.clip(lower=0), [*BANDS, np.inf], right=False, labels=BANDS).astype("Int64")


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[(raw.pay > 0) & (raw.left_month != 1)].reset_index(drop=True)  # paid in January and still there on the 31st
    out = d.drop(columns=["left_month", "reason", "months"])
    out["tenure"] = tenure(d.months, d.left_month)
    out["state"] = out.city.str[:2]
    out["resigned"] = (d.reason == RESIGNED).astype(int)
    return out


def main() -> None:
    d = prepare(duckdb.sql(QUERY.format(files=(DATA / "raw" / "rais_2025_*.parquet").as_posix())).df())
    d = d.sample(frac=1, random_state=SEED).reset_index(drop=True)
    d.insert(0, "id", range(len(d)))
    cut = int(len(d) * (1 - TEST))
    train, test = d[:cut], d[cut:]
    folder = DATA / "rais"
    folder.mkdir(parents=True, exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    test.drop(columns="resigned").to_csv(folder / "test.csv", index=False)
    test[["id", "resigned"]].to_csv(folder / "solution.csv", index=False)  # opened once, at the end
    test[["id"]].assign(resigned=0.5).to_csv(folder / "sample_submission.csv", index=False)
    info = {"rows": len(d), "train": len(train), "test": len(test), "resigned": float(train.resigned.mean())}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(info)


if __name__ == "__main__":
    main()
