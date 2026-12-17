"""Data access for all three projects.

Source: the open Transfermarkt dataset maintained at
https://github.com/dcaribou/transfermarkt-datasets (refreshed weekly). One dataset
covers everything the projects need: match results, player appearances
(goals / assists / minutes), player profiles and market-value history.

Files are downloaded once into ``data/raw/`` and cached. Pass ``synthetic=True``
(or set ``PLML_SYNTHETIC=1``) to use a generated dataset with the same schema,
which is handy for tests and for trying the code without a network connection.
"""
from __future__ import annotations

import os
import shutil
import urllib.request
from functools import lru_cache
from pathlib import Path

import pandas as pd

BASE_URL = os.environ.get(
    "TM_DATA_URL", "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
)
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("PLML_DATA_DIR", ROOT / "data" / "raw"))
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

TABLES = ["competitions", "clubs", "games", "players", "appearances", "player_valuations", "transfers"]
PREMIER_LEAGUE = "GB1"
TOP5_LEAGUES = ["GB1", "ES1", "IT1", "L1", "FR1"]  # England, Spain, Italy, Germany, France
DATE_COLUMNS = ["date", "date_of_birth", "contract_expiration_date", "transfer_date"]


def use_synthetic(flag: bool | None = None) -> bool:
    if flag is not None:
        return flag
    return os.environ.get("PLML_SYNTHETIC", "0") not in ("", "0", "false", "False")


def download(tables: list[str] | None = None, force: bool = False) -> None:
    """Download the CSVs (gzip) into data/raw/. Skips files that already exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for table in tables or TABLES:
        dest = RAW_DIR / f"{table}.csv.gz"
        if dest.exists() and not force:
            continue
        url = f"{BASE_URL}/{table}.csv.gz"
        print(f"  downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "uefa-champions-league/1.0"})
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.rename(dest)


@lru_cache(maxsize=None)
def _load_cached(table: str, synthetic: bool) -> pd.DataFrame:
    if synthetic:
        from common.synthetic import make_dataset

        return make_dataset()[table]
    path = RAW_DIR / f"{table}.csv.gz"
    if not path.exists():
        download([table])
    df = pd.read_csv(path, low_memory=False)
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def load(table: str, synthetic: bool | None = None) -> pd.DataFrame:
    """Return a fresh copy of one table as a DataFrame."""
    return _load_cached(table, use_synthetic(synthetic)).copy()


def require_columns(df: pd.DataFrame, cols: list[str], table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"{table}.csv is missing columns {missing}. The upstream schema may have "
            f"changed; available columns: {list(df.columns)}"
        )


# ---------------------------------------------------------------- club names
_SUFFIXES = [
    " Association Football Club", " Football Club", " Futbol Club", " A.F.C.", " F.C.",
    " AFC", " FC", " Fútbol Club", " Club",
]
_ALIASES = {
    "Manchester United": "Man Utd", "Manchester City": "Man City",
    "Tottenham Hotspur": "Tottenham", "Wolverhampton Wanderers": "Wolves",
    "Brighton and Hove Albion": "Brighton", "Brighton & Hove Albion": "Brighton",
    "Nottingham Forest": "Nott'm Forest", "Newcastle United": "Newcastle",
    "West Ham United": "West Ham", "Leeds United": "Leeds",
}


def short_name(name: str) -> str:
    """'Arsenal Football Club' -> 'Arsenal', 'Manchester United Football Club' -> 'Man Utd'."""
    if not isinstance(name, str):
        return str(name)
    out = name
    for suf in _SUFFIXES:
        if out.endswith(suf):
            out = out[: -len(suf)]
    return _ALIASES.get(out.strip(), out.strip())


def resolve_club(query: str, clubs: pd.DataFrame) -> pd.Series:
    """Find a club row by a loose name ('arsenal', 'man utd', 'spurs')."""
    import difflib

    q = query.strip().lower()
    q = {"spurs": "tottenham", "man u": "man utd", "united": "man utd"}.get(q, q)
    names = clubs["name"].astype(str)
    short = names.map(short_name).str.lower()
    for candidates in (short == q, names.str.lower() == q, short.str.contains(q, regex=False),
                       names.str.lower().str.contains(q, regex=False)):
        hits = clubs[candidates.values]
        if len(hits) == 1:
            return hits.iloc[0]
        if len(hits) > 1:
            opts = ", ".join(sorted(hits["name"].map(short_name).unique())[:10])
            raise ValueError(f"'{query}' matches several clubs: {opts}. Be more specific.")
    close = difflib.get_close_matches(q, short.tolist(), n=5, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise ValueError(f"No club matches '{query}'.{hint}")
