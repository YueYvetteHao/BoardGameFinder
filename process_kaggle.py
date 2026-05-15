"""
Merge the four Kaggle CSV files, deduplicate by game_id, save to data/games.json.

CSVs:
  data/kaggle_cache/bgg_dataset.csv                   (~20 343 games, semicolon-sep)
  data/kaggle_cache/board-game-data/bgg_db_1806.csv   (~4 999 games, comma-sep)
  data/kaggle_cache/board-game-data/bgg_db_2017_04.csv
  data/kaggle_cache/board-game-data/bgg_db_2018_01.csv

Usage:
    python process_kaggle.py
"""

import json
import os

import pandas as pd
from tqdm import tqdm

from config import GAMES_FILE

# ── file registry ──────────────────────────────────────────────────────────────

CSV_FILES = [
    # (path, separator, normalizer_key, encoding)
    ("data/kaggle_cache/bgg_dataset.csv",                    ";", "new", "utf-8-sig"),
    ("data/kaggle_cache/board-game-data/bgg_db_1806.csv",    ",", "old", "latin-1"),
    ("data/kaggle_cache/board-game-data/bgg_db_2017_04.csv", ",", "old", "latin-1"),
    ("data/kaggle_cache/board-game-data/bgg_db_2018_01.csv", ",", "old", "latin-1"),
]


# ── normalizers ────────────────────────────────────────────────────────────────

def _fix_decimal(series: pd.Series) -> pd.Series:
    """Replace European comma-decimals with dots."""
    return series.astype(str).str.replace(",", ".", regex=False)


def _to_id(series: pd.Series) -> pd.Series:
    """Convert a float-ish ID column (e.g. 174430.0) to a clean integer string."""
    return pd.to_numeric(series, errors="coerce").dropna().astype(int).astype(str)


def normalize_new(df: pd.DataFrame) -> pd.DataFrame:
    """bgg_dataset.csv  (semicolon-separated, European decimals, no description)."""
    df.columns = df.columns.str.strip()
    return pd.DataFrame({
        "game_id":      _to_id(df["ID"]),
        "title":        df["Name"].astype(str),
        "year":         df["Year Published"].astype(str),
        "min_players":  df["Min Players"].astype(str),
        "max_players":  df["Max Players"].astype(str),
        "playing_time": df["Play Time"].astype(str),
        "min_age":      df["Min Age"].astype(str),
        "avg_rating":   _fix_decimal(df["Rating Average"]),
        "num_ratings":  df["Users Rated"].astype(str),
        "complexity":   _fix_decimal(df["Complexity Average"]),
        "bgg_rank":     df["BGG Rank"].astype(str),
        "mechanics":    df["Mechanics"].fillna("").astype(str),
        "categories":   df["Domains"].fillna("").astype(str),
        "description":  "",
    })


def normalize_old(df: pd.DataFrame) -> pd.DataFrame:
    """bgg_db_*.csv  (comma-separated)."""
    return pd.DataFrame({
        "game_id":      _to_id(df["game_id"]),
        "title":        df["names"].astype(str),
        "year":         df["year"].astype(str),
        "min_players":  df["min_players"].astype(str),
        "max_players":  df["max_players"].astype(str),
        "playing_time": df["avg_time"].astype(str),
        "min_age":      df["age"].astype(str),
        "avg_rating":   df["avg_rating"].astype(str),
        "num_ratings":  df["num_votes"].astype(str),
        "complexity":   df["weight"].astype(str),
        "bgg_rank":     df["rank"].astype(str),
        "mechanics":    df["mechanic"].fillna("").astype(str),
        "categories":   df["category"].fillna("").astype(str),
        "description":  "",
    })


NORMALIZERS = {"new": normalize_new, "old": normalize_old}


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs("data", exist_ok=True)

    frames: list[pd.DataFrame] = []
    print("Loading CSVs:\n")

    for path, sep, key, enc in tqdm(CSV_FILES, desc="Files"):
        df_raw = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
        df_norm = NORMALIZERS[key](df_raw)
        print(f"  {os.path.basename(path):<30}  {len(df_norm):>6} rows")
        frames.append(df_norm)

    combined = pd.concat(frames, ignore_index=True)
    print(f"\nTotal rows before dedup : {len(combined):>6}")

    # Deduplicate: keep the row with the highest num_ratings for each game_id
    # (more ratings = richer / more current record)
    combined["_num_ratings_int"] = pd.to_numeric(combined["num_ratings"], errors="coerce").fillna(0)
    combined.sort_values("_num_ratings_int", ascending=False, inplace=True)
    deduped = combined.drop_duplicates(subset="game_id", keep="first").drop(columns=["_num_ratings_int"])
    print(f"Total rows after  dedup : {len(deduped):>6}")
    print(f"Duplicates removed      : {len(combined) - len(deduped):>6}")

    # Convert to list-of-dicts, splitting mechanics/categories on comma
    games = []
    for row in deduped.to_dict("records"):
        games.append({
            "id":           row["game_id"],
            "title":        row["title"],
            "year":         row["year"],
            "description":  row["description"],
            "min_players":  row["min_players"],
            "max_players":  row["max_players"],
            "playing_time": row["playing_time"],
            "min_age":      row["min_age"],
            "avg_rating":   row["avg_rating"],
            "num_ratings":  row["num_ratings"],
            "complexity":   row["complexity"],
            "bgg_rank":     row["bgg_rank"],
            "categories":   [v.strip() for v in row["categories"].split(",") if v.strip()],
            "mechanics":    [v.strip() for v in row["mechanics"].split(",") if v.strip()],
        })

    with open(GAMES_FILE, "w", encoding="utf-8") as f:
        json.dump(games, f, ensure_ascii=False, indent=2)

    print(f"\nSaved {len(games)} games → {GAMES_FILE}")


if __name__ == "__main__":
    main()
