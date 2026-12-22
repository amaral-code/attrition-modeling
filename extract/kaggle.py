"""Downloads a competition with your own account.

1. Enter the competition on kaggle.com and accept the rules.
2. In Settings > API, create a token. Save kaggle.json in ~/.kaggle/ (never in this folder).
3. python -m extract.kaggle playground-series-s6e12
"""

import json
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import requests

from extract.rais import DATA

URL = "https://www.kaggle.com/api/v1/competitions/data/download-all"


def credentials(home: Path) -> tuple[str, str]:
    path = home / ".kaggle" / "kaggle.json"
    if not path.exists():
        raise SystemExit(f"Token not found in {path}. Create one in kaggle.com/settings.")
    c = json.loads(path.read_text(encoding="utf-8"))
    return c["username"], c["key"]


def main() -> None:
    name = sys.argv[1]
    answer = requests.get(f"{URL}/{name}", auth=credentials(Path.home()), timeout=300)
    if answer.status_code == 403:
        raise SystemExit(f"Accept the rules first: https://www.kaggle.com/competitions/{name}/rules")
    answer.raise_for_status()
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BytesIO(answer.content)) as z:
        for wanted in ("train.csv", "test.csv", "sample_submission.csv"):
            (folder / wanted).write_bytes(z.read(wanted))
    print(f"{folder}: ready")


if __name__ == "__main__":
    main()
