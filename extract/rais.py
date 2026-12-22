"""Real attrition data: technology workers of Brazil who were employed on 1 January 2025, and whether they left during the year.

python -m extract.rais <folder with the RAIS 2025 .7z files>
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def unpack(archive: Path, folder: Path) -> Path:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    tar = Path(os.environ.get("SYSTEMROOT", "")) / "System32" / "tar.exe"
    subprocess.run([str(tar) if tar.exists() else "bsdtar", "-xf", str(archive), "-C", str(folder)], check=True)
    return next(f for f in folder.rglob("*") if f.is_file())


def technology(text: Path, out: Path) -> int:
    """Keeps every column, as text, of the rows with a technology occupation."""
    with text.open("rb") as f:
        raw = f.readline()
    encoding = "utf-8" if b"\xc3" in raw else "latin-1"
    line = raw.decode(encoding).lstrip("\ufeff").strip()
    sep = ";" if line.count(";") > line.count(",") else ","
    names = []
    for h in (h.strip().strip('"') for h in line.split(sep)):
        names.append(h if h not in names else h + " 2")
    cbo = next(n for n in names if n.startswith("CBO"))
    columns = ", ".join("'" + n.replace("'", "''") + "': 'varchar'" for n in names)
    with duckdb.connect(config={"threads": 6, "memory_limit": "6GB"}) as con:
        con.execute(f"""copy (select * from read_csv('{text.as_posix()}', delim='{sep}', quote='"', header=true, columns={{{columns}}}, encoding='{encoding}')
            where lpad(trim("{cbo}"), 6, '0') in (select occupation from read_csv('{(ROOT / 'extract' / 'occupations.csv').as_posix()}', header=true, types={{'occupation': 'varchar'}})))
            to '{out.as_posix()}' (format parquet, compression zstd)""")
        return con.execute(f"select count(*) from read_parquet('{out.as_posix()}')").fetchone()[0]


def main() -> None:
    for archive in sorted(Path(sys.argv[1]).glob("rais_2025_*.7z")):
        out = DATA / "raw" / f"{archive.stem}.parquet"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        folder = DATA / "tmp" / archive.stem
        text = unpack(archive, folder)
        print(archive.name, f"{technology(text, out.with_suffix('.part')):,} technology contracts", flush=True)
        out.with_suffix(".part").replace(out)
        shutil.rmtree(folder)


if __name__ == "__main__":
    main()
