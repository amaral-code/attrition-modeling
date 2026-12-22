"""Writes dashboard/data.json from results/. It is the only file the page reads."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", ROOT / "dashboard" / "data.json"
PCT = {"d": 1, "suf": "%"}
TENURE = {"0": "under 3 months", "3": "3 to 6 months", "6": "6 to 12 months", "12": "12 to 18 months", "18": "18 to 24 months", "24": "2 to 3 years", "36": "3 to 4 years", "48": "4 to 5 years",
          "60": "5 to 7 years", "84": "7 to 10 years", "120": "10 to 15 years", "180": "15 to 20 years", "240": "over 20 years"}
STATES = {"11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO", "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL", "28": "SE", "29": "BA", "31": "MG", "32": "ES",
          "33": "RJ", "35": "SP", "41": "PR", "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF"}
ENOUGH = 300


def build() -> dict:
    n = json.loads((RESULTS / "numbers.json").read_text(encoding="utf-8"))
    log, cal, effect = (pd.read_csv(RESULTS / f"{f}.csv") for f in ("experiments_rais", "calibration", "influence"))
    r = pd.read_csv(RESULTS / "rates.csv", dtype={"group": str}).query("people >= @ENOUGH")
    group = {v: g for v, g in r.groupby("variable", sort=False)}
    ten = n["top"][1]
    bars = lambda g, label: {"rows": [{"label": label(x.group), "v": [round(100 * x.resigned, 1)], "note": f"{x.people:,} people"} for x in g.itertuples()]}  # noqa: E731
    return {
        "title": "Who will resign this year?",
        "question": "On 31 January, a head of people decides who to talk to first. The metric is how many of the year's resignations are in the list.",
        "answer": f"In a year, {100 * n['resigned']:.1f}% of technology workers resign. In the 10% with the highest risk, {100 * ten['resigned']:.0f}% do: the list is {ten['times_average']:.1f} times better than chance and has {100 * ten['of_all']:.0f}% of all resignations.",
        "kpis": [
            {"label": "People in the study", "value": f"{n['rows'] / 1000:.0f}k", "note": "technology workers, RAIS 2025"},
            {"label": "AUC on people never seen", "value": f"{n['auc_test']:.3f}", "note": f"95% interval {n['auc_low']:.3f} to {n['auc_high']:.3f}"},
            {"label": "Resigned, top 10%", "value": f"{100 * ten['resigned']:.0f}%", "note": f"average {100 * n['resigned']:.1f}%"},
            {"label": "Resignations in the top 30%", "value": f"{100 * n['top'][3]['of_all']:.0f}%", "note": "30% if the list was random"},
        ],
        "charts": [
            {"title": "The first two years are the risk", "subtitle": "Resigned from February to December, by tenure on 1 January", "type": "bar", "format": PCT, "data": bars(group["tenure"], TENURE.get)},
            {"title": "Pay against the same job in the same state", "subtitle": "Resigned, by pay compared with the median", "type": "bar", "format": PCT, "data": bars(group["pay_band"], str)},
            {"title": "Does the forecast mean what it says?", "subtitle": "People in ten groups, from the lowest to the highest risk", "type": "bar", "format": PCT,
             "data": {"names": ["Forecast", "Resigned"], "rows": [{"label": f"Group {x.part + 1:.0f}", "v": [round(100 * x.predicted, 1), round(100 * x.observed, 1)]} for x in cal.itertuples()]}},
            {"title": "What moves the forecast", "subtitle": "Average effect of each variable (SHAP, log-odds)", "type": "bar", "format": {"d": 2}, "data": {"rows": [{"label": x.variable, "v": [round(x.effect, 3)]} for x in effect.head(12).itertuples()]},
             "note": "An effect is not a cause: it shows what the model uses."},
            {"title": "Resignations by state", "subtitle": "Share of technology workers", "type": "brazil", "format": PCT, "data": {"values": {STATES[x.group]: round(100 * x.resigned, 1) for x in group["state"].itertuples()}, "notes": {STATES[x.group]: f"{x.people:,} people" for x in group["state"].itertuples()}}},
            {"title": "Resignations by age", "subtitle": "Age in 2025", "type": "bar", "format": PCT, "data": bars(group["age_band"], str)},
            {"title": "Diary of experiments", "subtitle": "Five folds, the same for all. An idea stays only if it wins in every fold", "type": "table", "wide": True,
             "data": {"cols": ["Experiment", "Idea", "AUC", "Gain", "Decision"], "rows": [[x.experiment[2:].replace("_", " "), x.idea, x.auc, x.gain, x.decision] for x in log.itertuples()], "formats": [{}, {}, {"d": 4}, {"d": 4}, {}]}},
        ],
        "source": "Ministry of Labour, RAIS 2025: contracts under the labour law, employed on 31 January 2025. Resigned means that the worker asked to leave.",
        "repo": "https://github.com/amaral-code/attrition-modeling",
    }


def main() -> None:
    OUT.write_text(json.dumps(build(), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print("dashboard/data.json written")


if __name__ == "__main__":
    main()
