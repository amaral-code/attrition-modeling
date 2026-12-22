# Diary of experiments

All on the same five folds of 540 thousand training rows. The full table is in [`results/experiments_rais.csv`](../results/experiments_rais.csv).

**0. Same probability for everybody.** AUC 0.500, as it should be.

**1. Logistic regression.** 0.6877. One-hot categories and smooth curves for age, pay and hours. It already does most of the work, and can be explained to anyone.

**2. LightGBM.** 0.7042, better in every fold. This is the reference for what comes next.

**3. Pay against the same job in the same state.** I was sure this one would help: people who earn less than their colleagues leave more (12.3% against 6.3%). The AUC did not move (−0.0001). The trees already had pay, occupation and state. Dropped.

**4. Rates of resignation by city, industry and job.** +0.0005, but not in every fold, and the error is as large as the gain. Dropped, although the average looked better.

**5. Bigger trees and more rounds.** +0.0001. The model had already learned what these columns have to say.

**6. Slower and smaller trees.** −0.0012. Stopped learning too early.

**7. XGBoost with rates by category.** −0.0012 alone.

**8. Average of LightGBM and XGBoost.** +0.0016, in every fold, with an error of 0.0001. Two models that are worse or equal alone correct each other. Kept.

## After choosing

- **Test set, opened once:** 0.7046 (0.701 to 0.708).
- **Employers never seen:** 0.682 with LightGBM. The file does not name the company, so I used city, industry and legal nature together as a stand-in. Part of what the model knows is about the employer, not the person.
- **Without sex, race, disability and nationality:** 0.7029 against 0.7042. Without age as well: 0.6873. I recommend the first one. Age matters more, and the decision to use it belongs to the company and its lawyers, not to the model.
- **Calibration:** in ten groups by risk, the forecast and what happened differ by 0.4 point at most.

## What gave the answer away

The file describes the whole year, so many columns were written after the resignation. Before any model I took out December pay, months worked, days of sick leave, reason and month of leaving, and company size on 31 December.

Tenure needed care. The file has the tenure on the last day of work. I bring it back to 1 January and keep only wide bands, because the exact day of leaving is unknown and small differences would separate who left from who stayed.

## In the Kaggle competition

On 22 December 2026 the same code ran on Playground Series S6E12, whose data is synthetic. A model could not tell train from test (AUC 0.500), so I expected the folds and the leaderboard to agree. They did: 0.8359 in the folds, 0.8372 in the public score.

Place 1,712 of 2,554 is not a good place. The first is 0.008 ahead, and I made no column for this data. What I take from it is that the folds can be trusted, so the next ideas can be judged at home and not by the leaderboard.
