import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import polars as pl
import numpy as np
from src.config import RAW_DATA_DIR
from src.models.elo import EloModel
from src.data.feature_store import FeatureStore
from src.models.xgboost_model import XGBoostMatchPredictor
from src.evaluation.backtest import calculate_rps

def main():
    csv_path = RAW_DATA_DIR / "results.csv"
    if not csv_path.exists():
        print("Run scripts/download_datasets.py first.")
        return

    print("Loading match results...")
    df = pl.read_csv(str(csv_path), null_values=["NA"])
    df = df.filter(pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null())
    df = df.filter(pl.col("date").str.to_date() >= pl.date(2024, 1, 1)).sort("date")
    print(f"Loaded {df.height} matches since 2024.")

    # 1. Fit Elo and collect historical match list
    elo = EloModel()
    matches = []
    
    print("\nFitting Elo ratings and building history...")
    for row in df.iter_rows(named=True):
        matches.append({
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "home_goals": int(row["home_score"]),
            "away_goals": int(row["away_score"]),
            "is_neutral": bool(row["neutral"]),
            "match_type": "friendly"
        })
        elo.update_ratings(
            row["home_team"], row["away_team"], 
            int(row["home_score"]), int(row["away_score"]),
            match_type="friendly", is_neutral=bool(row["neutral"])
        )

    # 2. Build training and test sets
    # Train on first 80%, test on remaining 20%
    split_idx = int(len(matches) * 0.8)
    train_matches = matches[:split_idx]
    test_matches = matches[split_idx:]

    print(f"Split data: {len(train_matches)} train matches, {len(test_matches)} test matches.")

    # Reset Elo for clean extraction
    elo = EloModel()
    store = FeatureStore()
    
    X_train = []
    y_train = []
    
    print("\nExtracting features for training set...")
    history = []
    for idx, m in enumerate(train_matches):
        # We need historical context for recent form calculations
        if idx > 30:  # Allow warmup window for form features
            features = store.build_match_features(
                m["home_team"], m["away_team"], m["is_neutral"], m["match_type"],
                elo, history
            )
            X_train.append(features)
            
            # Map outcome (0: home_win, 1: draw, 2: away_win)
            if m["home_goals"] > m["away_goals"]:
                outcome = 0
            elif m["home_goals"] == m["away_goals"]:
                outcome = 1
            else:
                outcome = 2
            y_train.append(outcome)
            
        history.append(m)
        elo.update_ratings(m["home_team"], m["away_team"], m["home_goals"], m["away_goals"])

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    print("\nTraining XGBoost Match Predictor...")
    xgb_model = XGBoostMatchPredictor()
    xgb_model.train(X_train, y_train)
    print("XGBoost training complete.")

    print("\nEvaluating on test set...")
    correct = 0
    rps_scores = []

    for m in test_matches:
        features = store.build_match_features(
            m["home_team"], m["away_team"], m["is_neutral"], m["match_type"],
            elo, history
        )
        probs = xgb_model.predict_probabilities(features)
        
        # Map actual outcome
        if m["home_goals"] > m["away_goals"]:
            actual = "home_win"
            actual_idx = 0
        elif m["home_goals"] == m["away_goals"]:
            actual = "draw"
            actual_idx = 1
        else:
            actual = "away_win"
            actual_idx = 2

        pred_idx = np.argmax(probs)
        if pred_idx == actual_idx:
            correct += 1
            
        rps = calculate_rps(probs, actual)
        rps_scores.append(rps)

        # Update running stats
        history.append(m)
        elo.update_ratings(m["home_team"], m["away_team"], m["home_goals"], m["away_goals"])

    accuracy = correct / len(test_matches)
    mean_rps = np.mean(rps_scores)
    
    print("-------------------------------------------")
    print(f"XGBoost Test Accuracy: {accuracy*100:.2f}%")
    print(f"XGBoost Test Mean RPS: {mean_rps:.4f}")
    print("-------------------------------------------")

if __name__ == "__main__":
    main()
