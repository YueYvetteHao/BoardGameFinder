"""
Backup Step 1 – Download BGG data from Kaggle instead of scraping BGG directly.

Dataset: mrpantherson/board-game-data
  (~5 000 games, single CSV, includes descriptions, categories, mechanics, ratings)

Setup:
  1. pip install kaggle
  2. Place your Kaggle API token at ~/.kaggle/kaggle.json
     (download from https://www.kaggle.com/settings → API → Create New Token)
  3. python fetch_kaggle.py

Output: data/games.json  (same format as fetch_bgg.py)
"""

import json
import os
import subprocess
import zipfile

import pandas as pd

from config import GAMES_FILE

DATASET   = "mrpantherson/board-game-data"
ZIP_NAME  = "bgg_db_2017_04.csv.zip"
CSV_NAME  = "bgg_db_2017_04.csv"
CACHE_DIR = "data/kaggle_cache"


def download_dataset() -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    csv_path = os.path.join(CACHE_DIR, CSV_NAME)
    if os.path.exists(csv_path):
        print(f"Using cached file: {csv_path}")
        return csv_path

    print(f"Downloading {DATASET} from Kaggle …")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET, "-p", CACHE_DIR],
        check=True,
    )

    zip_path = os.path.join(CACHE_DIR, ZIP_NAME)
    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(CACHE_DIR)
        os.remove(zip_path)

    if not os.path.exists(csv_path):
        # Fallback: pick whatever CSV was extracted
        csvs = [f for f in os.listdir(CACHE_DIR) if f.endswith(".csv")]
        if not csvs:
            raise FileNotFoundError("No CSV found after download. Check Kaggle credentials.")
        csv_path = os.path.join(CACHE_DIR, csvs[0])
        print(f"Using extracted file: {csv_path}")

    return csv_path


def parse_list_field(value: str) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def convert_to_games_json(csv_path: str) -> list[dict]:
    df = pd.read_csv(csv_path, encoding="latin-1")
    print(f"Loaded {len(df)} rows from {csv_path}")

    # Normalise column names to lowercase with underscores
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Column aliases – the CSV uses different names in some versions
    col = {
        "id":          next((c for c in ["game_id", "id", "bggid"] if c in df.columns), None),
        "title":       next((c for c in ["names", "name", "title"] if c in df.columns), None),
        "year":        next((c for c in ["yearpublished", "year_published", "year"] if c in df.columns), None),
        "description": next((c for c in ["description"] if c in df.columns), None),
        "min_players": next((c for c in ["min_players", "minplayers"] if c in df.columns), None),
        "max_players": next((c for c in ["max_players", "maxplayers"] if c in df.columns), None),
        "playing_time":next((c for c in ["avg_time", "playingtime", "playing_time"] if c in df.columns), None),
        "min_age":     next((c for c in ["min_age", "minage"] if c in df.columns), None),
        "avg_rating":  next((c for c in ["average_rating", "avg_rating", "avgrating"] if c in df.columns), None),
        "num_ratings": next((c for c in ["num_votes", "num_ratings", "numvotes"] if c in df.columns), None),
        "complexity":  next((c for c in ["weight", "complexity", "averageweight"] if c in df.columns), None),
        "bgg_rank":    next((c for c in ["rank", "bgg_rank", "bggrank"] if c in df.columns), None),
        "categories":  next((c for c in ["category", "categories"] if c in df.columns), None),
        "mechanics":   next((c for c in ["mechanic", "mechanics"] if c in df.columns), None),
    }

    missing = [k for k, v in col.items() if v is None and k not in ("complexity", "description")]
    if missing:
        print(f"⚠️  Could not map columns: {missing}")
        print(f"   Available columns: {list(df.columns)}")

    games = []
    for _, row in df.iterrows():
        def get(key, default="N/A"):
            c = col.get(key)
            if c is None:
                return default
            v = row.get(c, default)
            return str(v) if pd.notna(v) else default

        description = get("description", "")
        num_ratings = get("num_ratings", "0")

        try:
            if int(float(num_ratings)) < 50 or not description:
                continue
        except (ValueError, TypeError):
            continue

        games.append({
            "id":           get("id"),
            "title":        get("title"),
            "year":         get("year"),
            "description":  description,
            "min_players":  get("min_players"),
            "max_players":  get("max_players"),
            "playing_time": get("playing_time"),
            "min_age":      get("min_age"),
            "avg_rating":   get("avg_rating"),
            "num_ratings":  num_ratings,
            "complexity":   get("complexity"),
            "bgg_rank":     get("bgg_rank"),
            "categories":   parse_list_field(get("categories", "")),
            "mechanics":    parse_list_field(get("mechanics", "")),
        })

    return games


def main():
    os.makedirs("data", exist_ok=True)
    csv_path = download_dataset()
    games    = convert_to_games_json(csv_path)
    print(f"Valid games after filtering: {len(games)}")

    with open(GAMES_FILE, "w", encoding="utf-8") as f:
        json.dump(games, f, ensure_ascii=False, indent=2)
    print(f"Saved → {GAMES_FILE}")


if __name__ == "__main__":
    main()
