"""One command for a folder in the format of a competition: experiments, final model and submission.csv.

python run.py data/rais                          real data (see README for how to create it)
python run.py data/playground-series-s6e12       after python -m extract.kaggle playground-series-s6e12
"""

import subprocess
import sys

if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/rais"
    steps = [["analysis.experiments", folder], ["analysis.run", folder]] + ([["dashboard.build"]] if folder.rstrip("/\\").endswith("rais") else [])
    for step in steps:
        subprocess.run([sys.executable, "-m", *step], check=True)
