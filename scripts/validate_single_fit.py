import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import polars as pl
import numpy as np
import time
from src.config import RAW_DATA_DIR
from src.models.elo import EloModel
from src.models.dixon_coles import DixonColesModel

def main():
    csv_path = RAW_DATA_DIR / "results.csv"
    if not csv_path.exists():
        print("Run scripts/download_datasets.py first.")
        return

    print("Loading matches...")
    df = pl.read_csv(str(csv_path), null_values=["NA"])
    df = df.filter(pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null())
    df = df.filter(pl.col("date").str.to_date() >= pl.date(2025, 1, 1)).sort("date")
    print(f"Filtered to {df.height} matches from 2025 onwards.")

    matches = []
    for row in df.iter_rows(named=True):
        matches.append({
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "home_goals": int(row["home_score"]),
            "away_goals": int(row["away_score"]),
            "is_neutral": bool(row["neutral"]),
            "match_type": "friendly"
        })

    print("\nFitting Elo rating system...")
    elo = EloModel()
    for m in matches:
        elo.update_ratings(
            m['home_team'], m['away_team'], 
            m['home_goals'], m['away_goals'],
            match_type=m['match_type'],
            is_neutral=m['is_neutral']
        )
    print("Elo ratings successfully initialized.")

    print("\nFitting Dixon-Coles Bivariate Poisson (MLE optimization)...")
    start = time.time()
    dc = DixonColesModel()
    dc.fit(matches)
    fit_time = time.time() - start
    print(f"Dixon-Coles successfully fitted in {fit_time:.2f} seconds.")

    # Let's predict a marquee matchup: Brazil vs Argentina
    print("\n-------------------------------------------")
    print("Match Prediction: Brazil vs Argentina (Neutral Venue)")
    print("-------------------------------------------")
    
    # 1. Elo prediction
    elo_prob = elo.get_match_probabilities("Brazil", "Argentina", is_neutral=True)
    print(f"Elo Model Prediction:")
    print(f"  P(Brazil Win):    {elo_prob[0]*100:.2f}%")
    print(f"  P(Draw):          {elo_prob[1]*100:.2f}%")
    print(f"  P(Argentina Win): {elo_prob[2]*100:.2f}%")

    # 2. Dixon-Coles prediction
    dc_prob = dc.predict_match_outcome("Brazil", "Argentina", is_neutral=True)
    print(f"\nDixon-Coles Model Prediction:")
    print(f"  P(Brazil Win):    {dc_prob[0]*100:.2f}%")
    print(f"  P(Draw):          {dc_prob[1]*100:.2f}%")
    print(f"  P(Argentina Win): {dc_prob[2]*100:.2f}%")

    # Predict scoreline matrix
    score_matrix = dc.predict_score_probabilities("Brazil", "Argentina", is_neutral=True)
    most_likely_score = np.unravel_index(np.argmax(score_matrix), score_matrix.shape)
    print(f"\nMost Likely Scoreline: {most_likely_score[0]}-{most_likely_score[1]} (Probability: {score_matrix[most_likely_score]*100:.2f}%)")
    print("-------------------------------------------")

if __name__ == "__main__":
    main()
