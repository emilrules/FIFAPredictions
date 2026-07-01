import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import polars as pl
import numpy as np
from src.config import RAW_DATA_DIR
from src.models.elo import EloModel
from src.models.dixon_coles import DixonColesModel
from src.evaluation.backtest import run_walk_forward_backtest

def main():
    csv_path = RAW_DATA_DIR / "results.csv"
    if not csv_path.exists():
        print(f"Error: {csv_path} does not exist. Run scripts/download_datasets.py first.")
        return

    print("Loading historical matches...")
    # Read international results
    df = pl.read_csv(str(csv_path), null_values=["NA"])
    df = df.filter(pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null())
    print(f"Loaded {df.height} matches in total.")

    # Filter to modern matches (e.g., from 2018 onwards) for faster fitting and relevance
    df = df.filter(pl.col("date").str.to_date() >= pl.date(2018, 1, 1))
    
    # Sort matches chronologically
    df = df.sort("date")
    print(f"Filtered to {df.height} matches from 2018-01-01 onwards.")

    # Map columns to matches list of dicts
    matches = []
    for row in df.iter_rows(named=True):
        # Determine match type / weight
        tournament = row.get("tournament", "").lower()
        if "world cup" in tournament:
            match_type = "wc_group"  # Simplified baseline
        elif "qualification" in tournament or "qualifying" in tournament:
            match_type = "qualifier"
        else:
            match_type = "friendly"

        matches.append({
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "home_goals": int(row["home_score"]) if row["home_score"] is not None else 0,
            "away_goals": int(row["away_score"]) if row["away_score"] is not None else 0,
            "is_neutral": bool(row["neutral"]),
            "match_type": match_type
        })

    elo = EloModel()
    dc = DixonColesModel()

    # We will backtest on the last 200 matches (e.g. recent 2026 qualifiers and friendly fixtures)
    total_len = len(matches)
    start_idx = total_len - 200
    
    print(f"Running walk-forward backtest (starting at match {start_idx} out of {total_len}, step size 20)...")
    results = run_walk_forward_backtest(matches, start_index=start_idx, step_size=20, elo_model=elo, dc_model=dc)

    print("\nReal Backtest Complete!")
    print("---------------------------------")
    print(f"Total Matches Predicted: {results['total_predictions']}")
    print(f"Elo Model Accuracy:      {results['elo']['accuracy'] * 100:.2f}%")
    print(f"Elo Model Mean RPS:      {results['elo']['mean_rps']:.4f}")
    print(f"Dixon-Coles Accuracy:    {results['dixon_coles']['accuracy'] * 100:.2f}%")
    print(f"Dixon-Coles Mean RPS:    {results['dixon_coles']['mean_rps']:.4f}")
    print("---------------------------------")

if __name__ == "__main__":
    main()
